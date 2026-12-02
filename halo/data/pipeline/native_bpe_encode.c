/* Native C11 BPE regex pre-tokenizers, merge engine, canonical marker, and Arrow encode/materialize. */
#include "native_bpe_internal.h"

/* Thread-local L2-resident word cache for out-of-vocab / multi-token pieces. */
#define WC_SLOTS 4096u
#define WC_MASK (WC_SLOTS - 1u)
#define WC_MAX_KEY 64u
#define WC_MAX_ARENA (1024u * 1024u)

typedef struct {
    uint64_t hash;
    uint64_t key_data;
    int32_t val_data;
    uint16_t key_len;
    uint16_t val_len;
} WordCacheEntry;

typedef struct {
    WordCacheEntry *slots;
    U8Buf key_arena;
    I32Buf val_arena;
} WordCache;

static void wc_init(WordCache *c) {
    c->slots = (WordCacheEntry *)calloc(WC_SLOTS, sizeof(WordCacheEntry));
    memset(&c->key_arena, 0, sizeof(c->key_arena));
    memset(&c->val_arena, 0, sizeof(c->val_arena));
    u8_reserve(&c->key_arena, 64 * 1024);
    i32_reserve(&c->val_arena, 16 * 1024);
}

static void wc_free(WordCache *c) {
    free(c->slots);
    u8_free(&c->key_arena);
    i32_free(&c->val_arena);
}

static inline bool wc_lookup(const WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, I32Buf *out) {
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

static inline void wc_store(WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, const int32_t *ids, size_t n) {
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
    i32_free(&hs->touched);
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
        int32_t best_a = -1, best_b = -1, best_merged = -1;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t rank;
            int32_t merged;
            if (merges_find(&m->merges, syms[i], syms[i + 1], &rank, &merged) && rank < best_rank) {
                best_rank = rank;
                best_a = syms[i];
                best_b = syms[i + 1];
                best_merged = merged;
            }
        }
        if (best_rank == UINT32_MAX) break;
        size_t w = 0;
        for (size_t i = 0; i < n;) {
            if (i + 1 < n && syms[i] == best_a && syms[i + 1] == best_b) {
                syms[w++] = best_merged;
                i += 2;
            } else {
                syms[w++] = syms[i++];
            }
        }
        n = w;
    }
    *n_ptr = n;
}

static void bpe_heap(const BpeModel *m, HeapScratch *hs) {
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
    while (hs->heap_len > 0) {
        uint32_t cur_rank = (uint32_t)(hs->heap[0].rank_pos >> 32);
        hs->touched.len = 0;
        while (hs->heap_len > 0 && (uint32_t)(hs->heap[0].rank_pos >> 32) == cur_rank) {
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
            i32_push(&hs->touched, i);
        }
        for (size_t t = 0; t < hs->touched.len; ++t) {
            int32_t i = hs->touched.data[t];
            if (!alive[i]) continue;
            if (prev[i] >= 0) {
                int32_t p = prev[i];
                int32_t q = next[p];
                uint32_t rank;
                int32_t merged;
                if (q >= 0 && merges_find(&m->merges, syms[p], syms[q], &rank, &merged)) {
                    HeapItem it = {(((uint64_t)rank) << 32) | (uint32_t)p, merged, syms[p], syms[q]};
                    hs_push(hs, it);
                }
            }
            if (next[i] >= 0) {
                int32_t q = next[i];
                uint32_t rank;
                int32_t merged;
                if (merges_find(&m->merges, syms[i], syms[q], &rank, &merged)) {
                    HeapItem it = {(((uint64_t)rank) << 32) | (uint32_t)i, merged, syms[i], syms[q]};
                    hs_push(hs, it);
                }
            }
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
    int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h);
    if (direct >= 0) {
        i32_push(out, direct);
        return;
    }
    if (len <= WC_MAX_KEY && wc_lookup(cache, ptr, (uint32_t)len, h, out)) return;
    if (len <= 64) {
        int32_t syms[64];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short(m, syms, &n);
        wc_store(cache, ptr, (uint32_t)len, h, syms, n);
        if (n == 1) i32_push(out, syms[0]);
        else i32_append(out, syms, n);
    } else {
        i32_reserve(&hs->syms, len);
        hs->syms.len = len;
        for (size_t i = 0; i < len; ++i) hs->syms.data[i] = m->byte_to_id[ptr[i]];
        bpe_heap(m, hs);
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
        if (wc_lookup(cache, s, (uint32_t)len, h, out)) return;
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
        bpe_heap(m, hs);
        n = hs->syms.len;
    }
    if (len <= WC_MAX_KEY && n > 0) wc_store(cache, s, (uint32_t)len, h, hs->syms.data, n);
    if (n == 1) i32_push(out, hs->syms.data[0]);
    else if (n > 1) i32_append(out, hs->syms.data, n);
}

static void encode_doc(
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
            bpe_heap(m, &hs);
            if (hs.syms.len == 1 && hs.syms.data[0] == s->id) s->len_flags |= CANONICAL_BIT;
        }
    }
    hs_free(&hs);
}

void bpe_mark_canonical_parallel(BpeModel *m, int32_t num_threads) {
    MarkCtx mctx = {m, num_threads};
    run_parallel(num_threads, mark_canonical_worker, &mctx);
}

/* Tokenization result & parallel execution. */
typedef struct {
    I32Buf values;
    int32_t *lengths;
    size_t num_rows;
    I64Buf fallbacks;
    U8Buf fallback_reasons;
} TokChunk;

typedef struct {
    int64_t num_docs;
    int64_t native_tokens;
    TokChunk *chunks;
    size_t num_chunks;
    I64Buf fallback_indices;
    U8Buf fallback_reasons;
} TokenizeRunResult;

typedef struct {
    const BpeModel *m;
    int64_t num_rows;
    const void *offsets_ptr;
    int offsets_is_i64;
    int64_t array_offset;
    const uint8_t *data_ptr;
    const uint8_t *validity_ptr;
    const int64_t *row_indices;
    int32_t cap;
    bool add_eos;
    int32_t eos_id;
    bool check_nfc;
    int64_t chunk_size;
    int64_t num_chunks;
    TokChunk *chunks;
    _Atomic int64_t next_chunk;
} EncodeCtx;

static inline int64_t enc_get_off(const EncodeCtx *ctx, int64_t idx) {
    if (ctx->offsets_is_i64) return ((const int64_t *)ctx->offsets_ptr)[idx + ctx->array_offset];
    return ((const int32_t *)ctx->offsets_ptr)[idx + ctx->array_offset];
}

static inline bool enc_is_valid(const EncodeCtx *ctx, int64_t idx) {
    if (!ctx->validity_ptr) return true;
    int64_t bit = idx + ctx->array_offset;
    return (ctx->validity_ptr[bit >> 3] & (1u << (bit & 7))) != 0;
}

static void encode_worker(int32_t tid, void *arg) {
    (void)tid;
    EncodeCtx *ctx = (EncodeCtx *)arg;
    WordCache cache;
    HeapScratch hs;
    wc_init(&cache);
    hs_init(&hs);
    while (true) {
        int64_t cid = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (cid >= ctx->num_chunks) break;
        int64_t start_row = cid * ctx->chunk_size;
        int64_t end_row = start_row + ctx->chunk_size;
        if (end_row > ctx->num_rows) end_row = ctx->num_rows;
        TokChunk *out = &ctx->chunks[cid];
        out->num_rows = (size_t)(end_row - start_row);
        out->lengths = (int32_t *)malloc(out->num_rows * sizeof(int32_t));
        int64_t est_bytes = 0;
        if (!ctx->row_indices) {
            est_bytes = enc_get_off(ctx, end_row) - enc_get_off(ctx, start_row);
        } else {
            for (int64_t r = start_row; r < end_row; ++r) {
                int64_t ar = ctx->row_indices[r];
                est_bytes += enc_get_off(ctx, ar + 1) - enc_get_off(ctx, ar);
            }
        }
        i32_reserve(&out->values, (size_t)(est_bytes / 3 + (end_row - start_row) * 2 + 64));

        for (int64_t r = start_row; r < end_row; ++r) {
            int64_t ar = ctx->row_indices ? ctx->row_indices[r] : r;
            int64_t s0 = enc_get_off(ctx, ar);
            int64_t s1 = enc_get_off(ctx, ar + 1);
            if (!enc_is_valid(ctx, ar) || s1 <= s0) {
                out->lengths[r - start_row] = -1;
                continue;
            }
            const uint8_t *ptr = ctx->data_ptr + s0;
            size_t slen = (size_t)(s1 - s0);
            int fb = bpe_doc_needs_fallback(ctx->m, ptr, slen, ctx->check_nfc);
            if (fb != 0) {
                out->lengths[r - start_row] = -2;
                i64_push(&out->fallbacks, r);
                u8_push(&out->fallback_reasons, (uint8_t)fb);
                continue;
            }
            size_t before = out->values.len;
            encode_doc(ctx->m, ptr, slen, &cache, &out->values, &hs);
            size_t doc_len = out->values.len - before;
            if (ctx->cap >= 0 && doc_len > (size_t)ctx->cap) {
                doc_len = (size_t)ctx->cap;
                out->values.len = before + doc_len;
            }
            if (ctx->add_eos) {
                i32_push(&out->values, ctx->eos_id);
                ++doc_len;
            }
            out->lengths[r - start_row] = (doc_len == 0) ? -1 : (int32_t)doc_len;
        }
    }
    wc_free(&cache);
    hs_free(&hs);
}

void *bpe_encode_arrow(
    void *handle,
    int64_t num_rows,
    const void *offsets_ptr,
    int offsets_is_i64,
    int64_t array_offset,
    const uint8_t *data_ptr,
    const uint8_t *validity_ptr,
    const int64_t *row_indices,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    TokenizeRunResult *res = (TokenizeRunResult *)calloc(1, sizeof(TokenizeRunResult));
    if (num_rows <= 0) return res;
    int64_t chunk_size = (row_indices != NULL && num_rows < 2048) ? 8 : 256;
    int64_t num_chunks = (num_rows + chunk_size - 1) / chunk_size;
    int32_t nthreads = num_threads < 1 ? 1 : (num_threads > num_chunks ? (int32_t)num_chunks : num_threads);
    res->chunks = (TokChunk *)calloc((size_t)num_chunks, sizeof(TokChunk));
    res->num_chunks = (size_t)num_chunks;

    bool add_eos = (append_eos != 0 && eos_id >= 0);
    int32_t cap = (truncate != 0) ? (add_eos ? max_length - 1 : max_length) : -1;
    EncodeCtx ctx = {
        (const BpeModel *)handle, num_rows, offsets_ptr, offsets_is_i64, array_offset,
        data_ptr, validity_ptr, row_indices, cap, add_eos, eos_id, check_nfc != 0,
        chunk_size, num_chunks, res->chunks, 0
    };
    atomic_init(&ctx.next_chunk, 0);
    run_parallel(nthreads, encode_worker, &ctx);

    int64_t kept_rows = 0, native_toks = 0;
    for (size_t cid = 0; cid < res->num_chunks; ++cid) {
        TokChunk *c = &res->chunks[cid];
        native_toks += (int64_t)c->values.len;
        for (size_t i = 0; i < c->num_rows; ++i) {
            if (c->lengths[i] != -1) ++kept_rows;
        }
        for (size_t i = 0; i < c->fallbacks.len; ++i) {
            i64_push(&res->fallback_indices, c->fallbacks.data[i]);
            u8_push(&res->fallback_reasons, c->fallback_reasons.data[i]);
        }
    }
    res->num_docs = kept_rows;
    res->native_tokens = native_toks;
    return res;
}

int64_t tok_result_num_docs(void *r) { return ((TokenizeRunResult *)r)->num_docs; }
int64_t tok_result_total_tokens(void *r) { return ((TokenizeRunResult *)r)->native_tokens; }
int64_t tok_result_num_fallbacks(void *r) { return (int64_t)((TokenizeRunResult *)r)->fallback_indices.len; }
const int64_t *tok_result_fallbacks(void *r) { return ((TokenizeRunResult *)r)->fallback_indices.data; }
const uint8_t *tok_result_fallback_reasons(void *r) { return ((TokenizeRunResult *)r)->fallback_reasons.data; }

typedef struct {
    const TokenizeRunResult *res;
    const int64_t *chunk_dst_off;
    const int64_t *chunk_fb_start;
    int64_t fb_count;
    const int64_t *fb_offsets;
    const int32_t *fb_values;
    int32_t *out_values;
    int32_t nthreads;
} TokMatCtx;

static void tok_mat_worker(int32_t tid, void *arg) {
    TokMatCtx *ctx = (TokMatCtx *)arg;
    for (size_t cid = (size_t)tid; cid < ctx->res->num_chunks; cid += (size_t)ctx->nthreads) {
        const TokChunk *chunk = &ctx->res->chunks[cid];
        int32_t *dst = ctx->out_values + ctx->chunk_dst_off[cid];
        if (ctx->chunk_fb_start[cid] == ctx->chunk_fb_start[cid + 1]) {
            if (chunk->values.len > 0) memcpy(dst, chunk->values.data, chunk->values.len * sizeof(int32_t));
        } else {
            const int32_t *src = chunk->values.data;
            size_t src_pos = 0, pending = 0;
            int64_t k = ctx->chunk_fb_start[cid];
            for (size_t i = 0; i < chunk->num_rows; ++i) {
                int32_t l = chunk->lengths[i];
                if (l == -1) continue;
                if (l == -2) {
                    if (pending > 0) {
                        memcpy(dst, src + src_pos, pending * sizeof(int32_t));
                        dst += pending;
                        src_pos += pending;
                        pending = 0;
                    }
                    int64_t f0 = (k < ctx->fb_count) ? ctx->fb_offsets[k] : 0;
                    int64_t f1 = (k < ctx->fb_count) ? ctx->fb_offsets[k + 1] : 0;
                    ++k;
                    if (f1 > f0) {
                        size_t n = (size_t)(f1 - f0);
                        memcpy(dst, ctx->fb_values + f0, n * sizeof(int32_t));
                        dst += n;
                    }
                } else if (l > 0) {
                    pending += (size_t)l;
                }
            }
            if (pending > 0) memcpy(dst, src + src_pos, pending * sizeof(int32_t));
        }
    }
}

int64_t tok_result_materialize(
    void *r_ptr,
    int64_t fb_count,
    const int64_t *fb_offsets,
    const int32_t *fb_values,
    int64_t *out_offsets,
    int32_t *out_values,
    int32_t num_threads
) {
    const TokenizeRunResult *res = (const TokenizeRunResult *)r_ptr;
    size_t nc = res->num_chunks;
    int64_t *chunk_dst_off = (int64_t *)calloc(nc + 1, sizeof(int64_t));
    int64_t *chunk_fb_start = (int64_t *)calloc(nc + 1, sizeof(int64_t));

    int64_t out_row = 0, tok_cursor = 0, fb_k = 0;
    out_offsets[0] = 0;
    for (size_t cid = 0; cid < nc; ++cid) {
        chunk_dst_off[cid] = tok_cursor;
        chunk_fb_start[cid] = fb_k;
        const TokChunk *c = &res->chunks[cid];
        for (size_t i = 0; i < c->num_rows; ++i) {
            int32_t l = c->lengths[i];
            if (l == -1) continue;
            if (l == -2) {
                int64_t flen = (fb_k < fb_count) ? (fb_offsets[fb_k + 1] - fb_offsets[fb_k]) : 0;
                ++fb_k;
                if (flen <= 0) continue;
                tok_cursor += flen;
                out_offsets[++out_row] = tok_cursor;
            } else if (l > 0) {
                tok_cursor += l;
                out_offsets[++out_row] = tok_cursor;
            }
        }
    }
    chunk_dst_off[nc] = tok_cursor;
    chunk_fb_start[nc] = fb_k;

    int32_t nt = num_threads < 1 ? 1 : (num_threads > (int32_t)nc ? (int32_t)nc : num_threads);
    if (tok_cursor < 100000) nt = 1;
    TokMatCtx ctx = {res, chunk_dst_off, chunk_fb_start, fb_count, fb_offsets, fb_values, out_values, nt};
    run_parallel(nt, tok_mat_worker, &ctx);
    free(chunk_dst_off);
    free(chunk_fb_start);
    return out_row;
}

void tok_result_destroy(void *r_ptr) {
    if (!r_ptr) return;
    TokenizeRunResult *res = (TokenizeRunResult *)r_ptr;
    for (size_t i = 0; i < res->num_chunks; ++i) {
        i32_free(&res->chunks[i].values);
        free(res->chunks[i].lengths);
        i64_free(&res->chunks[i].fallbacks);
        u8_free(&res->chunks[i].fallback_reasons);
    }
    free(res->chunks);
    i64_free(&res->fallback_indices);
    u8_free(&res->fallback_reasons);
    free(res);
}
