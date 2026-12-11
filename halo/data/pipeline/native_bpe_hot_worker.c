/* Hot fused cl100k doc scanner & worker loop (-O1). */
#include "native_bpe_internal.h"

static inline uint64_t swar_non_ascii_letter_mask(uint64_t w) {
    uint64_t a = (w & 0x7F7F7F7F7F7F7F7FULL) | 0x2020202020202020ULL;
    uint64_t is_let = (a + 0x1F1F1F1F1F1F1F1FULL) & ~(a + 0x0505050505050505ULL) & ~w & 0x8080808080808080ULL;
    return is_let ^ 0x8080808080808080ULL;
}

static inline int32_t *emit_fc_k8_inline(
    const BpeModel *m, const uint8_t *ptr, size_t len, const uint8_t *doc_end, uint64_t k, ThreadCaches *tc, int32_t *op
) {
    uint32_t slot = fc_index(k, len);
    const FastPieceSlot *fs = &tc->fc[slot];
    if (__builtin_expect(fs->key8 == k && (fs->len_id0 >> 24) == (uint32_t)len, 1)) {
        op[0] = (int32_t)(fs->len_id0 & FC_MAX_ID);
        op[1] = fs->id1;
        return op + 1 + (fs->id1 >= 0);
    }
    return hot_emit_byte_level_piece_slow(m, ptr, len, doc_end, k, slot, tc, op);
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
        return hot_emit_byte_level_piece_slow(m, ptr, len, doc_end, k, slot, tc, op);
    }
    if (len == 1) {
        *op++ = m->byte_to_id[ptr[0]];
        return op;
    }
    if (len == 0) return op;
    return hot_emit_byte_level_piece_slow(m, ptr, len, doc_end, 0, 0, tc, op);
}

/* Single-pass cl100k pre-tokenizer + added-literal + exact UAX #15 NFC scan + BPE encode. */
int bpe_encode_doc_cl100k_fused(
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
                if (__builtin_expect(i + 8 <= len, 1)) {
                    uint64_t w;
                    memcpy(&w, s + i, 8);
                    uint64_t nl = swar_non_ascii_letter_mask(w) >> 8;
                    if (__builtin_expect(nl != 0, 1)) {
                        size_t plen = 1u + (size_t)(__builtin_ctzll(nl) >> 3);
                        size_t cur = i + plen;
                        if (__builtin_expect(s[cur] < 0x80, 1)) {
                            uint64_t k = w & (UINT64_MAX >> (64u - (unsigned)(plen << 3)));
                            op = emit_fc_k8_inline(m, s + i, plen, s_end, k, tc, op);
                            i = cur;
                            continue;
                        }
                        int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                        if (fb) return fb;
                        end = cur;
                        goto emit_piece;
                    }
                    size_t cur = i + 8;
                    while (cur + 8 <= len) {
                        uint64_t w2;
                        memcpy(&w2, s + cur, 8);
                        uint64_t nl2 = swar_non_ascii_letter_mask(w2);
                        if (nl2) {
                            cur += (size_t)(__builtin_ctzll(nl2) >> 3);
                            goto sp_let_done;
                        }
                        cur += 8;
                    }
                    while (cur < len && is_ascii_letter(s[cur])) ++cur;
                sp_let_done:
                    if (__builtin_expect(cur < len && s[cur] >= 0x80, 0)) {
                        int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                        if (fb) return fb;
                    }
                    end = cur;
                    goto emit_piece;
                }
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
                if (__builtin_expect(i + 8 <= len, 1)) {
                    uint64_t w;
                    memcpy(&w, s + i, 8);
                    uint64_t nl = swar_non_ascii_letter_mask(w);
                    if (__builtin_expect(nl != 0, 1)) {
                        size_t plen = (size_t)(__builtin_ctzll(nl) >> 3);
                        size_t cur = i + plen;
                        if (__builtin_expect(s[cur] < 0x80, 1)) {
                            if (plen >= 2) {
                                uint64_t k = w & (UINT64_MAX >> (64u - (unsigned)(plen << 3)));
                                op = emit_fc_k8_inline(m, s + i, plen, s_end, k, tc, op);
                            } else {
                                *op++ = m->byte_to_id[b0];
                            }
                            i = cur;
                            continue;
                        }
                        int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                        if (fb) return fb;
                        end = cur;
                        goto emit_piece;
                    }
                    size_t cur = i + 8;
                    while (cur + 8 <= len) {
                        uint64_t w2;
                        memcpy(&w2, s + cur, 8);
                        uint64_t nl2 = swar_non_ascii_letter_mask(w2);
                        if (nl2) {
                            cur += (size_t)(__builtin_ctzll(nl2) >> 3);
                            goto let_done;
                        }
                        cur += 8;
                    }
                    while (cur < len && is_ascii_letter(s[cur])) ++cur;
                let_done:
                    if (__builtin_expect(cur < len && s[cur] >= 0x80, 0)) {
                        int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, &st);
                        if (fb) return fb;
                    }
                    end = cur;
                    goto emit_piece;
                }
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
                size_t clen = match_contraction_ci(s + i, len - i);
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
    const bool use_cl100k_fused =
        m->regex_kind == REGEX_CL100K && m->is_byte_level &&
        (m->added_count == 0 || (m->single_added_byte >= 0 && ASCII_CLASS[(uint8_t)m->single_added_byte] == C_OTHER));
    const int fused_kind = use_cl100k_fused ? 1 : (bpe_can_use_sp_fused(m) ? 2 : 0);

    FastPieceSlot *fc = (fused_kind == 1) ? (FastPieceSlot *)calloc(FC_SLOTS, sizeof(FastPieceSlot)) : NULL;
    FastLongSlot *flc = (fused_kind == 1) ? (FastLongSlot *)calloc(FLC_SLOTS, sizeof(FastLongSlot)) : NULL;
    SpFastSlot *sp_fc = (fused_kind == 2) ? (SpFastSlot *)calloc(SP_FC_SLOTS, sizeof(SpFastSlot)) : NULL;
    SpLongSlot *sp_flc = (fused_kind == 2) ? (SpLongSlot *)calloc(SP_FLC_SLOTS, sizeof(SpLongSlot)) : NULL;
    WordCache wc;
    HeapScratch hs;
    if (fused_kind == 2) sp_wc_init(&wc);
    else hot_wc_init(&wc);
    hot_hs_init(&hs);
    ThreadCaches tc = {fc, flc, &wc, &hs};
    SpThreadCaches sc = {sp_fc, sp_flc, ctx->sp_sfc, ctx->sp_sflc, ctx->sp_sfc_mask, ctx->sp_sflc_mask, &wc, &hs};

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

            if (__builtin_expect(fused_kind != 0, 1)) {
                if (__builtin_expect(before + slen + 2 > slab->cap, 0)) {
                    i32_reserve(slab, before + slen + 2);
                }
                size_t doc_len = 0;
                int fb = (fused_kind == 1)
                    ? bpe_encode_doc_cl100k_fused(m, ptr, slen, ctx->check_nfc, &tc, slab->data + before, &doc_len)
                    : bpe_encode_doc_sp_fused(m, ptr, slen, &sc, slab->data + before, &doc_len);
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
    free(sp_fc);
    free(sp_flc);
    hot_wc_free(&wc);
    hot_hs_free(&hs);
}
