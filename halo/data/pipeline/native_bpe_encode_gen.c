/* Native C11 BPE heap/general fallback engine, canonical marker, and multi-chunk Arrow orchestration. */
#include "native_bpe_internal.h"

static inline bool wc_lookup_buf(const WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, I32Buf *out) {
    const WordCacheEntry *e = &c->slots[h & WC_MASK];
    if (e->hash != h || e->key_len != len) return false;
    if (len <= 8) {
        if (e->key_data != load_le_small(ptr, len)) return false;
    } else {
        if (!bytes_eq(c->key_arena.data + e->key_data, ptr, len)) return false;
    }
    if (e->val_len == 1) {
        i32_push(out, e->val_data);
    } else {
        i32_append(out, c->val_arena.data + e->val_data, e->val_len);
    }
    return true;
}

static inline void wc_store_buf(
    WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, const int32_t *ids, size_t n
) {
    if (len > WC_MAX_KEY || n == 0 || n > 65535) return;
    if (c->key_arena.len + len > WC_MAX_ARENA || c->val_arena.len + n > WC_MAX_ARENA / sizeof(int32_t)) {
        memset(c->slots, 0, WC_SLOTS * sizeof(WordCacheEntry));
        c->key_arena.len = 0;
        c->val_arena.len = 0;
    }
    WordCacheEntry *e = &c->slots[h & WC_MASK];
    e->hash = h;
    e->key_len = (uint16_t)len;
    e->val_len = (uint16_t)n;
    if (len <= 8) {
        e->key_data = load_le_small(ptr, len);
    } else {
        e->key_data = c->key_arena.len;
        u8_append(&c->key_arena, ptr, len);
    }
    if (n == 1) {
        e->val_data = ids[0];
    } else {
        e->val_data = (int32_t)c->val_arena.len;
        i32_append(&c->val_arena, ids, n);
    }
}

static void hs_init(HeapScratch *hs) {
    memset(hs, 0, sizeof(*hs));
    i32_reserve(&hs->syms, 512);
}

static void hs_free(HeapScratch *hs) {
    i32_free(&hs->syms);
    i32_free(&hs->prev);
    i32_free(&hs->next);
    u8_free(&hs->alive);
    free(hs->heap);
}

static inline void hs_push(HeapScratch *hs, HeapItem it) {
    if (hs->heap_len >= hs->heap_cap) {
        size_t nc = hs->heap_cap ? hs->heap_cap * 2 : 256;
        hs->heap = (HeapItem *)realloc(hs->heap, nc * sizeof(HeapItem));
        hs->heap_cap = nc;
    }
    size_t i = hs->heap_len++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (hs->heap[p].rank_pos <= it.rank_pos) break;
        hs->heap[i] = hs->heap[p];
        i = p;
    }
    hs->heap[i] = it;
}

static inline HeapItem hs_pop(HeapScratch *hs) {
    HeapItem top = hs->heap[0];
    HeapItem last = hs->heap[--hs->heap_len];
    size_t n = hs->heap_len;
    if (n > 0) {
        size_t i = 0;
        while (true) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t sm = (r < n && hs->heap[r].rank_pos < hs->heap[l].rank_pos) ? r : l;
            if (last.rank_pos <= hs->heap[sm].rank_pos) break;
            hs->heap[i] = hs->heap[sm];
            i = sm;
        }
        hs->heap[i] = last;
    }
    return top;
}

static inline void bpe_short(const BpeModel *m, int32_t *syms, size_t *n_ptr) {
    size_t n = *n_ptr;
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = 0;
        int32_t best_merged = -1;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t rank;
            int32_t merged;
            if (merges_find(&m->merges, syms[i], syms[i + 1], &rank, &merged) && rank < best_rank) {
                best_rank = rank;
                best_i = i;
                best_merged = merged;
            }
        }
        if (best_rank == UINT32_MAX) break;
        /* One merge at the lowest (rank, pos), as HF's Word::merge_all (see bpe_short_hot). */
        syms[best_i] = best_merged;
        --n;
        for (size_t i = best_i + 1; i < n; ++i) syms[i] = syms[i + 1];
    }
    *n_ptr = n;
}

void bpe_heap_run(const BpeModel *m, HeapScratch *hs) {
    const size_t n = hs->syms.len;
    if (n < 2) return;
    i32_reserve(&hs->prev, n);
    i32_reserve(&hs->next, n);
    u8_reserve(&hs->alive, n);
    int32_t *syms = hs->syms.data;
    int32_t *prev = hs->prev.data;
    int32_t *next = hs->next.data;
    uint8_t *alive = hs->alive.data;
    memset(alive, 1, n);
    hs->heap_len = 0;
    for (size_t i = 0; i < n; ++i) {
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        int32_t j = next[i];
        uint32_t rank;
        int32_t merged;
        if (merges_find(&m->merges, syms[i], syms[j], &rank, &merged)) {
            HeapItem it = {(((uint64_t)rank) << 32) | (uint32_t)i, merged, syms[i], syms[j]};
            hs_push(hs, it);
        }
    }
    /* One merge per pop, new neighbour pairs pushed at once, as HF's Word::merge_all: a pair made by this merge may
       rank below pairs still queued (see bpe_short_hot). */
    while (hs->heap_len > 0) {
        HeapItem it = hs_pop(hs);
        int32_t i = (int32_t)(it.rank_pos & 0xFFFFFFFFu);
        if (!alive[i]) continue;
        int32_t j = next[i];
        if (j < 0 || !alive[j] || syms[i] != it.a || syms[j] != it.b) continue;
        syms[i] = it.merged;
        alive[j] = 0;
        int32_t k = next[j];
        next[i] = k;
        if (k >= 0) prev[k] = i;
        uint32_t rank;
        int32_t merged;
        int32_t p = prev[i];
        if (p >= 0 && merges_find(&m->merges, syms[p], syms[i], &rank, &merged)) {
            HeapItem np = {(((uint64_t)rank) << 32) | (uint32_t)p, merged, syms[p], syms[i]};
            hs_push(hs, np);
        }
        if (k >= 0 && merges_find(&m->merges, syms[i], syms[k], &rank, &merged)) {
            HeapItem nn = {(((uint64_t)rank) << 32) | (uint32_t)i, merged, syms[i], syms[k]};
            hs_push(hs, nn);
        }
    }
    size_t w = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) syms[w++] = syms[i];
    hs->syms.len = w;
}

static inline void emit_byte_level_piece(
    const BpeModel *m, const uint8_t *ptr, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
) {
    if (len == 0) return;
    if (len == 1) {
        i32_push(out, m->byte_to_id[ptr[0]]);
        return;
    }
    uint64_t h = hash_bytes(ptr, len);
    if (len <= WC_MAX_KEY && wc_lookup_buf(cache, ptr, (uint32_t)len, h, out)) return;
    int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h);
    if (direct >= 0) {
        if (len <= WC_MAX_KEY) wc_store_buf(cache, ptr, (uint32_t)len, h, &direct, 1);
        i32_push(out, direct);
        return;
    }
    if (len <= 64) {
        int32_t syms[64];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short(m, syms, &n);
        wc_store_buf(cache, ptr, (uint32_t)len, h, syms, n);
        if (n == 1) i32_push(out, syms[0]);
        else i32_append(out, syms, n);
    } else {
        i32_reserve(&hs->syms, len);
        hs->syms.len = len;
        for (size_t i = 0; i < len; ++i) hs->syms.data[i] = m->byte_to_id[ptr[i]];
        bpe_heap_run(m, hs);
        i32_append(out, hs->syms.data, hs->syms.len);
    }
}

static void emit_sp_piece(
    const BpeModel *m, const uint8_t *s, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
) {
    if (len == 0) return;
    uint64_t h = 0;
    if (len <= WC_MAX_KEY) {
        h = hash_bytes(s, len);
        if (wc_lookup_buf(cache, s, (uint32_t)len, h, out)) return;
    }
    hs->syms.len = 0;
    i32_reserve(&hs->syms, len);
    size_t i = 0;
    while (i < len) {
        uint8_t b = s[i];
        if (b < 0x80) {
            int32_t id = m->sp_ascii_to_id[b];
            if (id >= 0) {
                i32_push(&hs->syms, id);
            } else if (b == ' ' && m->byte_fallback) {
                i32_push(&hs->syms, m->byte_to_id[0xE2]);
                i32_push(&hs->syms, m->byte_to_id[0x96]);
                i32_push(&hs->syms, m->byte_to_id[0x81]);
            } else if (m->byte_fallback) {
                i32_push(&hs->syms, m->byte_to_id[b]);
            } else if (m->unk_id >= 0) {
                if (!m->fuse_unk || hs->syms.len == 0 || hs->syms.data[hs->syms.len - 1] != m->unk_id) {
                    i32_push(&hs->syms, m->unk_id);
                }
            }
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t step = decode_utf8(s + i, len - i, &cp);
        int32_t id = vocab_find(&m->vocab, s + i, (uint32_t)step, hash_bytes(s + i, step));
        if (id >= 0) {
            i32_push(&hs->syms, id);
        } else if (m->byte_fallback) {
            for (size_t k = 0; k < step; ++k) i32_push(&hs->syms, m->byte_to_id[s[i + k]]);
        } else if (m->unk_id >= 0) {
            if (!m->fuse_unk || hs->syms.len == 0 || hs->syms.data[hs->syms.len - 1] != m->unk_id) {
                i32_push(&hs->syms, m->unk_id);
            }
        }
        i += step;
    }
    size_t n = hs->syms.len;
    if (n <= 64) {
        bpe_short(m, hs->syms.data, &n);
        hs->syms.len = n;
    } else {
        bpe_heap_run(m, hs);
        n = hs->syms.len;
    }
    if (len <= WC_MAX_KEY && n > 0) wc_store_buf(cache, s, (uint32_t)len, h, hs->syms.data, n);
    if (n == 1) i32_push(out, hs->syms.data[0]);
    else if (n > 1) i32_append(out, hs->syms.data, n);
}

void encode_doc_general(
    const BpeModel *m, const uint8_t *s, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
) {
    if (!m->is_byte_level) {
        if (m->sp_ascii_to_id[' '] < 0) {
            emit_sp_piece(m, s, len, cache, out, hs);
            return;
        }
        size_t start = 0, i = 1;
        while (i < len) {
            const void *hit = memchr(s + i, ' ', len - i);
            if (!hit) break;
            size_t pos = (size_t)((const uint8_t *)hit - s);
            uint8_t prev = s[pos - 1];
            if (prev < 0x80 && m->sp_break_before_space[prev]) {
                emit_sp_piece(m, s + start, pos - start, cache, out, hs);
                start = pos;
            }
            i = pos + 1;
        }
        emit_sp_piece(m, s + start, len - start, cache, out, hs);
        return;
    }
    if (m->regex_kind == REGEX_NONE) {
        emit_byte_level_piece(m, s, len, cache, out, hs);
        return;
    }
    size_t i = 0;
    if (m->regex_kind == REGEX_CL100K) {
        while (i < len) {
            size_t end = bpe_next_piece_cl100k(m, s, len, i);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    } else if (m->regex_kind == REGEX_O200K) {
        while (i < len) {
            size_t end = bpe_next_piece_o200k(m, s, len, i);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    } else if (m->regex_kind == REGEX_TEKKEN) {
        while (i < len) {
            size_t end = bpe_next_piece_tekken(m, s, len, i);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    } else if (m->regex_kind == REGEX_GPT2) {
        while (i < len) {
            size_t end = bpe_next_piece_gpt2(m, s, len, i);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    }
}

/* Parallel canonical-vocab marker. */
typedef struct { BpeModel *m; int32_t nt; } MarkCtx;

static void mark_canonical_worker(int32_t tid, void *arg) {
    MarkCtx *ctx = (MarkCtx *)arg;
    BpeModel *m = ctx->m;
    size_t nslots = m->vocab.cap;
    size_t start = (nslots * (size_t)tid) / (size_t)ctx->nt;
    size_t end = (nslots * (size_t)(tid + 1)) / (size_t)ctx->nt;
    HeapScratch hs;
    hs_init(&hs);
    for (size_t idx = start; idx < end; ++idx) {
        VocabSlot *s = &m->vocab.slots[idx];
        if (s->hash32 == 0) continue;
        uint32_t len = s->len_flags & LEN_MASK;
        if (len == 0) continue;
        if (len == 1) {
            if (m->byte_to_id[m->vocab.arena.data[s->offset]] == s->id) s->len_flags |= CANONICAL_BIT;
            continue;
        }
        const uint8_t *ptr = m->vocab.arena.data + s->offset;
        if (len <= 64) {
            int32_t syms[64];
            size_t n = len;
            for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
            bpe_short(m, syms, &n);
            if (n == 1 && syms[0] == s->id) s->len_flags |= CANONICAL_BIT;
        } else {
            i32_reserve(&hs.syms, len);
            hs.syms.len = len;
            for (size_t i = 0; i < len; ++i) hs.syms.data[i] = m->byte_to_id[ptr[i]];
            bpe_heap_run(m, &hs);
            if (hs.syms.len == 1 && hs.syms.data[0] == s->id) s->len_flags |= CANONICAL_BIT;
        }
    }
    hs_free(&hs);
}

void bpe_mark_canonical_parallel(BpeModel *m, int32_t num_threads) {
    MarkCtx mctx = {m, num_threads};
    run_parallel(num_threads, mark_canonical_worker, &mctx);
}

