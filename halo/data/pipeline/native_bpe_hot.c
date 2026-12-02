/* Hot BPE loop: L2 1-way 1+2-token branchless FastPieceCache & FastLongCache, O(L) bpe_short, fused cl100k. */
#include "native_bpe_internal.h"

#if defined(__GNUC__) || defined(__clang__)
#define HALO_NOINLINE __attribute__((noinline))
#else
#define HALO_NOINLINE
#endif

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

static inline bool wc_lookup_raw(
    const WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, int32_t **op_ptr
) {
    const WordCacheEntry *e = &c->slots[h & WC_MASK];
    if (e->hash != h || e->key_len != len) return false;
    if (len <= 8) {
        if (e->key_data != load_le_small(ptr, len)) return false;
    } else {
        if (!bytes_eq(c->key_arena.data + e->key_data, ptr, len)) return false;
    }
    int32_t *op = *op_ptr;
    if (e->val_len == 1) {
        *op++ = e->val_data;
    } else {
        memcpy(op, c->val_arena.data + e->val_data, (size_t)e->val_len * sizeof(int32_t));
        op += e->val_len;
    }
    *op_ptr = op;
    return true;
}

static inline void wc_store(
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

/* Incremental O(L) BPE merge on short symbol arrays (len <= 64). */
static void bpe_short_hot(const BpeModel *m, int32_t *syms, size_t *n_ptr) {
    size_t n = *n_ptr;
    if (n < 2) return;
    uint32_t prank[64];
    int32_t pmerged[64];
    for (size_t i = 0; i + 1 < n; ++i) {
        uint32_t rk;
        int32_t mg;
        if (merges_find(&m->merges, syms[i], syms[i + 1], &rk, &mg)) {
            prank[i] = rk;
            pmerged[i] = mg;
        } else {
            prank[i] = UINT32_MAX;
        }
    }
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (prank[i] < best_rank) {
                best_rank = prank[i];
                best_i = i;
            }
        }
        if (best_rank == UINT32_MAX) break;
        int32_t best_a = syms[best_i];
        int32_t best_b = syms[best_i + 1];
        int32_t best_merged = pmerged[best_i];
        size_t w = 0;
        uint64_t dirty = 0;
        for (size_t i = 0; i < n;) {
            if (i + 1 < n && syms[i] == best_a && syms[i + 1] == best_b) {
                syms[w] = best_merged;
                dirty |= (1ULL << w);
                ++w;
                i += 2;
            } else {
                syms[w] = syms[i];
                if (i + 1 < n) {
                    prank[w] = prank[i];
                    pmerged[w] = pmerged[i];
                }
                ++w;
                ++i;
            }
        }
        n = w;
        if (n < 2) break;
        uint64_t recompute = (dirty | (dirty >> 1)) & ((1ULL << (n - 1)) - 1ULL);
        while (recompute) {
            unsigned k = (unsigned)__builtin_ctzll(recompute);
            recompute &= recompute - 1ULL;
            uint32_t rk;
            int32_t mg;
            if (merges_find(&m->merges, syms[k], syms[k + 1], &rk, &mg)) {
                prank[k] = rk;
                pmerged[k] = mg;
            } else {
                prank[k] = UINT32_MAX;
            }
        }
    }
    *n_ptr = n;
}

static void hs_init_hot(HeapScratch *hs) {
    memset(hs, 0, sizeof(*hs));
    i32_reserve(&hs->syms, 512);
}

static void hs_free_hot(HeapScratch *hs) {
    i32_free(&hs->syms);
    i32_free(&hs->prev);
    i32_free(&hs->next);
    u8_free(&hs->alive);
    free(hs->heap);
    i32_free(&hs->touched);
}

static inline uint32_t fc_index(uint64_t k, size_t len) {
    return (uint32_t)(((k ^ (k >> 29) ^ ((uint64_t)len << 48)) * 0x9e3779b97f4a7c15ULL) >> (64u - FC_BITS));
}

static inline uint32_t flc_index(uint64_t k0, uint64_t k1, size_t len) {
    uint64_t mix = (k0 ^ (k1 * 0xbf58476d1ce4e5b9ULL) ^ ((uint64_t)len << 48));
    return (uint32_t)(((mix ^ (mix >> 29)) * 0x9e3779b97f4a7c15ULL) >> (64u - FLC_BITS));
}

typedef struct {
    FastPieceSlot *fc;
    FastLongSlot *flc;
    WordCache *wc;
    HeapScratch *hs;
} ThreadCaches;

/* Cold slow path when FastPieceCache misses or piece length > 8 bytes. */
static HALO_NOINLINE int32_t *emit_byte_level_piece_slow(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    const uint8_t *doc_end,
    uint64_t k8,
    uint32_t fc_slot,
    ThreadCaches *tc,
    int32_t *op
) {
    if (len <= 8) {
        uint64_t h8 = hash_u64(k8 ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL));
        h8 = h8 ? h8 : 1ULL;
        FastPieceSlot *fs = &tc->fc[fc_slot];
        int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h8);
        if (__builtin_expect(direct >= 0, 1)) {
            if ((uint32_t)direct <= FC_MAX_ID) {
                fs->key8 = k8;
                fs->len_id0 = ((uint32_t)len << 24) | (uint32_t)direct;
                fs->id1 = -1;
            }
            *op++ = direct;
            return op;
        }
        if (wc_lookup_raw(tc->wc, ptr, (uint32_t)len, h8, &op)) return op;
        int32_t syms[8];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short_hot(m, syms, &n);
        if (n == 1) {
            if ((uint32_t)syms[0] <= FC_MAX_ID) {
                fs->key8 = k8;
                fs->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
                fs->id1 = -1;
            }
            *op++ = syms[0];
        } else if (n == 2 && (uint32_t)syms[0] <= FC_MAX_ID && syms[1] >= 0) {
            fs->key8 = k8;
            fs->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
            fs->id1 = syms[1];
            *op++ = syms[0];
            *op++ = syms[1];
        } else {
            wc_store(tc->wc, ptr, (uint32_t)len, h8, syms, n);
            memcpy(op, syms, n * sizeof(int32_t));
            op += n;
        }
        return op;
    }

    if (len <= 16) {
        uint64_t k0;
        memcpy(&k0, ptr, 8);
        uint64_t k1 = load_le_small_safe(ptr + 8, len - 8, doc_end);
        FastLongSlot *fl = &tc->flc[flc_index(k0, k1, len)];
        if (__builtin_expect(fl->k0 == k0 && fl->k1 == k1 && (fl->len_id0 >> 24) == (uint32_t)len, 1)) {
            op[0] = (int32_t)(fl->len_id0 & FC_MAX_ID);
            op[1] = fl->id1;
            return op + 1 + (fl->id1 >= 0);
        }
        uint64_t h = hash_bytes(ptr, len);
        int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h);
        if (direct >= 0) {
            if ((uint32_t)direct <= FC_MAX_ID) {
                fl->k0 = k0;
                fl->k1 = k1;
                fl->len_id0 = ((uint32_t)len << 24) | (uint32_t)direct;
                fl->id1 = -1;
            }
            *op++ = direct;
            return op;
        }
        if (wc_lookup_raw(tc->wc, ptr, (uint32_t)len, h, &op)) return op;
        int32_t syms[16];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short_hot(m, syms, &n);
        if (n == 1) {
            if ((uint32_t)syms[0] <= FC_MAX_ID) {
                fl->k0 = k0;
                fl->k1 = k1;
                fl->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
                fl->id1 = -1;
            }
            *op++ = syms[0];
        } else if (n == 2 && (uint32_t)syms[0] <= FC_MAX_ID && syms[1] >= 0) {
            fl->k0 = k0;
            fl->k1 = k1;
            fl->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
            fl->id1 = syms[1];
            *op++ = syms[0];
            *op++ = syms[1];
        } else {
            wc_store(tc->wc, ptr, (uint32_t)len, h, syms, n);
            memcpy(op, syms, n * sizeof(int32_t));
            op += n;
        }
        return op;
    }

    uint64_t h = hash_bytes(ptr, len);
    if (len <= WC_MAX_KEY) {
        if (wc_lookup_raw(tc->wc, ptr, (uint32_t)len, h, &op)) return op;
        int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h);
        if (direct >= 0) {
            wc_store(tc->wc, ptr, (uint32_t)len, h, &direct, 1);
            *op++ = direct;
            return op;
        }
        int32_t syms[64];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short_hot(m, syms, &n);
        wc_store(tc->wc, ptr, (uint32_t)len, h, syms, n);
        memcpy(op, syms, n * sizeof(int32_t));
        op += n;
        return op;
    }

    int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h);
    if (direct >= 0) {
        *op++ = direct;
        return op;
    }
    i32_reserve(&tc->hs->syms, len);
    tc->hs->syms.len = len;
    for (size_t i = 0; i < len; ++i) tc->hs->syms.data[i] = m->byte_to_id[ptr[i]];
    bpe_heap_run(m, tc->hs);
    memcpy(op, tc->hs->syms.data, tc->hs->syms.len * sizeof(int32_t));
    op += tc->hs->syms.len;
    return op;
}

static inline int32_t *emit_byte_level_piece_fast(
    const BpeModel *m, const uint8_t *ptr, size_t len, const uint8_t *doc_end, ThreadCaches *tc, int32_t *op
) {
    if (__builtin_expect(len >= 2 && len <= 8, 1)) {
        uint64_t k = load_le_small_safe(ptr, len, doc_end);
        uint32_t slot = fc_index(k, len);
        const FastPieceSlot *fs = &tc->fc[slot];
        if (__builtin_expect(fs->key8 == k && (fs->len_id0 >> 24) == (uint32_t)len, 1)) {
            op[0] = (int32_t)(fs->len_id0 & FC_MAX_ID);
            op[1] = fs->id1;
            return op + 1 + (fs->id1 >= 0);
        }
        return emit_byte_level_piece_slow(m, ptr, len, doc_end, k, slot, tc, op);
    }
    if (len == 1) {
        *op++ = m->byte_to_id[ptr[0]];
        return op;
    }
    if (len == 0) return op;
    return emit_byte_level_piece_slow(m, ptr, len, doc_end, 0, 0, tc, op);
}

static inline size_t match_contraction_ci_hot(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

/* Single-pass cl100k pre-tokenizer + added-literal + exact UAX #15 NFC scan + BPE encode. */
static int encode_doc_cl100k_fused(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    bool check_nfc,
    ThreadCaches *tc,
    int32_t *op_start,
    size_t *out_written
) {
    const uint8_t *s_end = s + len;
    const bool do_nfc = check_nfc && m->needs_nfc;
    const bool has_sab = m->added_count > 0;
    const uint8_t sab = has_sab ? (uint8_t)m->single_added_byte : 0;

    LazyNfcState st = {SIZE_MAX, -1, false, 0};
    int32_t *op = op_start;
    size_t i = 0;

    while (i < len) {
        size_t end;
        uint8_t b0 = s[i];
        if (__builtin_expect(b0 < 0x80, 1)) {
            if (b0 == ' ' && i + 1 < len && is_ascii_letter(s[i + 1])) {
                size_t cur = i + 2;
                while (cur < len && is_ascii_letter(s[cur])) ++cur;
                if (__builtin_expect(cur < len && s[cur] >= 0x80, 0)) {
                    int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                    if (fb) return fb;
                }
                end = cur;
                goto emit_piece;
            }
            if (is_ascii_letter(b0)) {
                size_t cur = i + 1;
                while (cur < len && is_ascii_letter(s[cur])) ++cur;
                if (__builtin_expect(cur < len && s[cur] >= 0x80, 0)) {
                    int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                    if (fb) return fb;
                }
                end = cur;
                goto emit_piece;
            }
            if (__builtin_expect(has_sab && b0 == sab && match_added_at(m, s, len, i), 0)) return 1;

            uint8_t c0 = ASCII_CLASS[b0];
            if (b0 == '\'') {
                size_t clen = match_contraction_ci_hot(s + i, len - i);
                if (clen) {
                    end = i + clen;
                    goto emit_piece;
                }
            }
            if (c0 == C_NUM) {
                *op++ = m->byte_to_id[b0];
                ++i;
                continue;
            }
            if (b0 != '\r' && b0 != '\n' && i + 1 < len) {
                uint8_t b1 = s[i + 1];
                if (b1 < 0x80) {
                    if (is_ascii_letter(b1)) {
                        size_t cur = i + 2;
                        while (cur < len && is_ascii_letter(s[cur])) ++cur;
                        if (__builtin_expect(cur < len && s[cur] >= 0x80, 0)) {
                            int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                            if (fb) return fb;
                        }
                        end = cur;
                        goto emit_piece;
                    }
                } else {
                    uint32_t cp1 = 0;
                    size_t step1 = decode_utf8(s + i + 1, len - (i + 1), &cp1);
                    uint8_t raw1 = cp_raw(m, cp1);
                    if (is_letter(raw1 & 0x0Fu)) {
                        size_t cur = i + 1 + step1;
                        int fb = bpe_check_utf8_nfc(m, s, len, i + 1, cur, cp1, raw1, do_nfc, &st);
                        if (fb) return fb;
                        fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                        if (fb) return fb;
                        end = cur;
                        goto emit_piece;
                    }
                }
            }
            if (b0 == ' ' && i + 1 < len) {
                uint8_t b1 = s[i + 1];
                if (b1 < 0x80) {
                    if (ASCII_CLASS[b1] == C_OTHER) {
                        if (__builtin_expect(has_sab && b1 == sab && match_added_at(m, s, len, i + 1), 0)) return 1;
                        size_t cur = i + 2;
                        int fb = bpe_consume_not_s_l_n_checked(m, s, len, &cur, has_sab, sab, do_nfc, &st);
                        if (fb) return fb;
                        while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                        end = cur;
                        goto emit_piece;
                    }
                } else {
                    uint32_t cp1 = 0;
                    size_t step1 = decode_utf8(s + i + 1, len - (i + 1), &cp1);
                    uint8_t raw1 = cp_raw(m, cp1);
                    if (is_not_s_l_n(raw1 & 0x0Fu)) {
                        size_t cur = i + 1 + step1;
                        int fb = bpe_check_utf8_nfc(m, s, len, i + 1, cur, cp1, raw1, do_nfc, &st);
                        if (fb) return fb;
                        fb = bpe_consume_not_s_l_n_checked(m, s, len, &cur, has_sab, sab, do_nfc, &st);
                        if (fb) return fb;
                        while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                        end = cur;
                        goto emit_piece;
                    }
                }
            }
            if (c0 == C_OTHER) {
                size_t cur = i + 1;
                int fb = bpe_consume_not_s_l_n_checked(m, s, len, &cur, has_sab, sab, do_nfc, &st);
                if (fb) return fb;
                while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                end = cur;
                goto emit_piece;
            }
            {
                size_t cur = i, last_rn_end = i, prev_ws_start = i;
                bool saw_non_ascii = false;
                while (cur < len) {
                    uint8_t b = s[cur];
                    if (__builtin_expect(b < 0x80, 1)) {
                        if (ASCII_CLASS[b] != C_SPACE) break;
                        prev_ws_start = cur;
                        ++cur;
                        if (b == '\r' || b == '\n') last_rn_end = cur;
                    } else {
                        uint32_t cp = 0;
                        size_t step = decode_utf8(s + cur, len - cur, &cp);
                        if (cp_class(m, cp) != C_SPACE) break;
                        saw_non_ascii = true;
                        prev_ws_start = cur;
                        cur += step;
                    }
                }
                end = (last_rn_end > i) ? last_rn_end : ((cur < len && prev_ws_start > i) ? prev_ws_start : cur);
                if (__builtin_expect(saw_non_ascii, 0)) {
                    int fb = bpe_check_span_nfc(m, s, len, i, end, do_nfc, &st);
                    if (fb) return fb;
                }
                goto emit_piece;
            }
        } else {
            int fb = bpe_next_piece_cl100k_nonascii(m, s, len, i, has_sab, sab, do_nfc, &st, &end);
            if (fb) return fb;
        }

    emit_piece:
        op = emit_byte_level_piece_fast(m, s + i, end - i, s_end, tc, op);
        i = end;
    }

    *out_written = (size_t)(op - op_start);
    return 0;
}

static inline int64_t chunk_get_off(const ArrowStrChunk *c, int64_t local_idx) {
    if (c->offsets_is_i64) return ((const int64_t *)c->offsets_ptr)[local_idx + c->array_offset];
    return ((const int32_t *)c->offsets_ptr)[local_idx + c->array_offset];
}

static inline bool chunk_is_valid(const ArrowStrChunk *c, int64_t local_idx) {
    if (!c->validity_ptr) return true;
    int64_t bit = local_idx + c->array_offset;
    return (c->validity_ptr[bit >> 3] & (1u << (bit & 7))) != 0;
}

static inline int32_t find_in_chunk(const EncodeCtx *ctx, int64_t row, int32_t hint) {
    if (ctx->num_in_chunks == 1) return 0;
    const ArrowStrChunk *h = &ctx->in_chunks[hint];
    if (row >= h->row_start && row < h->row_start + h->num_rows) return hint;
    if (row >= h->row_start + h->num_rows && hint + 1 < ctx->num_in_chunks) {
        const ArrowStrChunk *nxt = &ctx->in_chunks[hint + 1];
        if (row < nxt->row_start + nxt->num_rows) return hint + 1;
    }
    int32_t lo = 0, hi = ctx->num_in_chunks - 1;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (row < ctx->in_chunks[mid].row_start + ctx->in_chunks[mid].num_rows) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

void encode_worker_hot(int32_t tid, void *arg) {
    EncodeCtx *ctx = (EncodeCtx *)arg;
    const BpeModel *m = ctx->m;
    const bool use_fused =
        m->regex_kind == REGEX_CL100K && m->is_byte_level &&
        (m->added_count == 0 || (m->single_added_byte >= 0 && ASCII_CLASS[(uint8_t)m->single_added_byte] == C_OTHER));

    FastPieceSlot *fc = (FastPieceSlot *)calloc(FC_SLOTS, sizeof(FastPieceSlot));
    FastLongSlot *flc = (FastLongSlot *)calloc(FLC_SLOTS, sizeof(FastLongSlot));
    WordCache wc;
    HeapScratch hs;
    wc_init(&wc);
    hs_init_hot(&hs);
    ThreadCaches tc = {fc, flc, &wc, &hs};

    I32Buf *slab = &ctx->slabs[tid];
    size_t init_cap = (size_t)(ctx->est_bytes_per_thread / 3 + 4096);
    if (init_cap < 4096) init_cap = 4096;
    i32_reserve(slab, init_cap);
    hint_hugepage(slab->data, slab->cap * sizeof(int32_t));

    int32_t ci_hint = 0;
    while (true) {
        int64_t cid = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (cid >= ctx->num_chunks) break;
        int64_t start_row = cid * ctx->chunk_size;
        int64_t end_row = start_row + ctx->chunk_size;
        if (end_row > ctx->total_rows) end_row = ctx->total_rows;
        TokChunk *out = &ctx->chunks[cid];
        out->slab_id = tid;
        out->slab_offset = slab->len;
        out->start_row = start_row;
        out->num_rows = (size_t)(end_row - start_row);
        int32_t *lengths = ctx->all_lengths + start_row;

        for (int64_t r = start_row; r < end_row; ++r) {
            int64_t ar = ctx->row_indices ? ctx->row_indices[r] : r;
            ci_hint = find_in_chunk(ctx, ar, ci_hint);
            const ArrowStrChunk *ic = &ctx->in_chunks[ci_hint];
            int64_t lr = ar - ic->row_start;
            int64_t s0 = chunk_get_off(ic, lr);
            int64_t s1 = chunk_get_off(ic, lr + 1);
            if (!chunk_is_valid(ic, lr) || s1 <= s0) {
                lengths[r - start_row] = -1;
                continue;
            }
            const uint8_t *ptr = ic->data_ptr + s0;
            size_t slen = (size_t)(s1 - s0);
            size_t before = slab->len;

            if (__builtin_expect(use_fused, 1)) {
                if (__builtin_expect(before + slen + 2 > slab->cap, 0)) {
                    i32_reserve(slab, before + slen + 2);
                }
                size_t doc_len = 0;
                int fb = encode_doc_cl100k_fused(m, ptr, slen, ctx->check_nfc, &tc, slab->data + before, &doc_len);
                if (__builtin_expect(fb != 0, 0)) {
                    lengths[r - start_row] = -2;
                    i64_push(&out->fallbacks, r);
                    u8_push(&out->fallback_reasons, (uint8_t)fb);
                    continue;
                }
                if (ctx->cap >= 0 && doc_len > (size_t)ctx->cap) doc_len = (size_t)ctx->cap;
                if (ctx->add_eos) {
                    slab->data[before + doc_len] = ctx->eos_id;
                    ++doc_len;
                }
                slab->len = before + doc_len;
                lengths[r - start_row] = (doc_len == 0) ? -1 : (int32_t)doc_len;
            } else {
                int fb = bpe_doc_needs_fallback(m, ptr, slen, ctx->check_nfc);
                if (fb != 0) {
                    lengths[r - start_row] = -2;
                    i64_push(&out->fallbacks, r);
                    u8_push(&out->fallback_reasons, (uint8_t)fb);
                    continue;
                }
                encode_doc_general(m, ptr, slen, &wc, slab, &hs);
                size_t doc_len = slab->len - before;
                if (ctx->cap >= 0 && doc_len > (size_t)ctx->cap) {
                    doc_len = (size_t)ctx->cap;
                    slab->len = before + doc_len;
                }
                if (ctx->add_eos) {
                    i32_push(slab, ctx->eos_id);
                    ++doc_len;
                }
                lengths[r - start_row] = (doc_len == 0) ? -1 : (int32_t)doc_len;
            }
        }
        out->num_tokens = slab->len - out->slab_offset;
    }

    free(fc);
    free(flc);
    wc_free(&wc);
    hs_free_hot(&hs);
}
