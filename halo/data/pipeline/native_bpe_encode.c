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

static void *bpe_encode_impl(
    const BpeModel *m,
    const ArrowStrChunk *in_chunks,
    int32_t num_in_chunks,
    int64_t total_rows,
    const int64_t *row_indices,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    TokenizeRunResult *res = (TokenizeRunResult *)calloc(1, sizeof(TokenizeRunResult));
    if (total_rows <= 0 || num_in_chunks <= 0) return res;

    int64_t chunk_size = (row_indices != NULL && total_rows < 2048) ? 8 : 256;
    int64_t num_chunks = (total_rows + chunk_size - 1) / chunk_size;
    int32_t nthreads = num_threads < 1 ? 1 : (num_threads > num_chunks ? (int32_t)num_chunks : num_threads);

    res->chunks = (TokChunk *)calloc((size_t)num_chunks, sizeof(TokChunk));
    res->num_chunks = (size_t)num_chunks;
    res->slabs = (I32Buf *)calloc((size_t)nthreads, sizeof(I32Buf));
    res->num_slabs = nthreads;
    res->all_lengths = (int32_t *)malloc((size_t)total_rows * sizeof(int32_t));

    int64_t total_bytes = 0;
    if (!row_indices) {
        for (int32_t c = 0; c < num_in_chunks; ++c) {
            const ArrowStrChunk *ic = &in_chunks[c];
            int64_t b0 = ic->offsets_is_i64 ? ((const int64_t *)ic->offsets_ptr)[ic->array_offset]
                                            : ((const int32_t *)ic->offsets_ptr)[ic->array_offset];
            int64_t b1 = ic->offsets_is_i64 ? ((const int64_t *)ic->offsets_ptr)[ic->num_rows + ic->array_offset]
                                            : ((const int32_t *)ic->offsets_ptr)[ic->num_rows + ic->array_offset];
            if (b1 > b0) total_bytes += (b1 - b0);
        }
    } else {
        total_bytes = total_rows * 256;
    }

    bool add_eos = (append_eos != 0 && eos_id >= 0);
    int32_t cap = (truncate != 0) ? (add_eos ? max_length - 1 : max_length) : -1;
    EncodeCtx ctx = {
        m,
        in_chunks,
        num_in_chunks,
        total_rows,
        row_indices,
        cap,
        add_eos,
        eos_id,
        check_nfc != 0,
        chunk_size,
        num_chunks,
        total_bytes / nthreads,
        res->slabs,
        res->all_lengths,
        res->chunks,
        0,
    };
    atomic_init(&ctx.next_chunk, 0);
    run_parallel(nthreads, encode_worker_hot, &ctx);

    int64_t kept_rows = 0, native_toks = 0;
    for (size_t cid = 0; cid < res->num_chunks; ++cid) {
        TokChunk *c = &res->chunks[cid];
        native_toks += (int64_t)c->num_tokens;
        const int32_t *lens = res->all_lengths + c->start_row;
        for (size_t i = 0; i < c->num_rows; ++i) {
            if (lens[i] != -1) ++kept_rows;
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

HALO_EXPORT void *bpe_encode_arrow(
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
    ArrowStrChunk one = {0, num_rows, offsets_ptr, offsets_is_i64, array_offset, data_ptr, validity_ptr};
    return bpe_encode_impl(
        (const BpeModel *)handle,
        &one,
        1,
        num_rows,
        row_indices,
        max_length,
        truncate,
        append_eos,
        eos_id,
        check_nfc,
        num_threads
    );
}

HALO_EXPORT void *bpe_encode_arrow_chunks(
    void *handle,
    int32_t num_in_chunks,
    const int64_t *chunk_num_rows,
    const void *const *chunk_offsets_ptrs,
    const int32_t *chunk_offsets_is_i64,
    const int64_t *chunk_array_offsets,
    const uint8_t *const *chunk_data_ptrs,
    const uint8_t *const *chunk_validity_ptrs,
    int64_t total_rows_override,
    const int64_t *row_indices,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    if (num_in_chunks <= 0) return calloc(1, sizeof(TokenizeRunResult));
    ArrowStrChunk *chunks = (ArrowStrChunk *)malloc((size_t)num_in_chunks * sizeof(ArrowStrChunk));
    int64_t rcur = 0;
    for (int32_t i = 0; i < num_in_chunks; ++i) {
        chunks[i].row_start = rcur;
        chunks[i].num_rows = chunk_num_rows[i];
        chunks[i].offsets_ptr = chunk_offsets_ptrs[i];
        chunks[i].offsets_is_i64 = chunk_offsets_is_i64[i];
        chunks[i].array_offset = chunk_array_offsets[i];
        chunks[i].data_ptr = chunk_data_ptrs[i];
        chunks[i].validity_ptr = chunk_validity_ptrs[i];
        rcur += chunk_num_rows[i];
    }
    int64_t total_rows = row_indices ? total_rows_override : rcur;
    void *res = bpe_encode_impl(
        (const BpeModel *)handle,
        chunks,
        num_in_chunks,
        total_rows,
        row_indices,
        max_length,
        truncate,
        append_eos,
        eos_id,
        check_nfc,
        num_threads
    );
    free(chunks);
    return res;
}

HALO_EXPORT int64_t tok_result_num_docs(void *r) { return ((TokenizeRunResult *)r)->num_docs; }
HALO_EXPORT int64_t tok_result_total_tokens(void *r) { return ((TokenizeRunResult *)r)->native_tokens; }
HALO_EXPORT int64_t tok_result_num_fallbacks(void *r) { return (int64_t)((TokenizeRunResult *)r)->fallback_indices.len; }
HALO_EXPORT const int64_t *tok_result_fallbacks(void *r) { return ((TokenizeRunResult *)r)->fallback_indices.data; }
HALO_EXPORT const uint8_t *tok_result_fallback_reasons(void *r) { return ((TokenizeRunResult *)r)->fallback_reasons.data; }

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
    const TokenizeRunResult *res = ctx->res;
    for (size_t cid = (size_t)tid; cid < res->num_chunks; cid += (size_t)ctx->nthreads) {
        const TokChunk *chunk = &res->chunks[cid];
        const int32_t *src = res->slabs[chunk->slab_id].data + chunk->slab_offset;
        int32_t *dst = ctx->out_values + ctx->chunk_dst_off[cid];
        if (ctx->chunk_fb_start[cid] == ctx->chunk_fb_start[cid + 1]) {
            if (chunk->num_tokens > 0) memcpy(dst, src, chunk->num_tokens * sizeof(int32_t));
        } else {
            const int32_t *lens = res->all_lengths + chunk->start_row;
            size_t src_pos = 0, pending = 0;
            int64_t k = ctx->chunk_fb_start[cid];
            for (size_t i = 0; i < chunk->num_rows; ++i) {
                int32_t l = lens[i];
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

HALO_EXPORT int64_t tok_result_materialize(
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
        const int32_t *lens = res->all_lengths + c->start_row;
        for (size_t i = 0; i < c->num_rows; ++i) {
            int32_t l = lens[i];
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

    if (out_values && tok_cursor > 0) hint_hugepage(out_values, (size_t)tok_cursor * sizeof(int32_t));
    int32_t nt = num_threads < 1 ? 1 : (num_threads > (int32_t)nc ? (int32_t)nc : num_threads);
    if (tok_cursor < 100000) nt = 1;
    TokMatCtx ctx = {res, chunk_dst_off, chunk_fb_start, fb_count, fb_offsets, fb_values, out_values, nt};
    run_parallel(nt, tok_mat_worker, &ctx);
    free(chunk_dst_off);
    free(chunk_fb_start);
    return out_row;
}

HALO_EXPORT void tok_result_destroy(void *r_ptr) {
    if (!r_ptr) return;
    TokenizeRunResult *res = (TokenizeRunResult *)r_ptr;
    for (int32_t t = 0; t < res->num_slabs; ++t) i32_free(&res->slabs[t]);
    free(res->slabs);
    free(res->all_lengths);
    for (size_t i = 0; i < res->num_chunks; ++i) {
        i64_free(&res->chunks[i].fallbacks);
        u8_free(&res->chunks[i].fallback_reasons);
    }
    free(res->chunks);
    i64_free(&res->fallback_indices);
    u8_free(&res->fallback_reasons);
    free(res);
}
