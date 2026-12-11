/* Hot fused SentencePiece (Replace " " -> U+2581) single-pass SWAR scanner (-O1). */
#include "native_bpe_internal.h"

static inline uint64_t sp_swar_non_ascii_letter_mask(uint64_t w) {
    uint64_t a = (w & 0x7F7F7F7F7F7F7F7FULL) | 0x2020202020202020ULL;
    uint64_t is_let = (a + 0x1F1F1F1F1F1F1F1FULL) & ~(a + 0x0505050505050505ULL) & ~w & 0x8080808080808080ULL;
    return is_let ^ 0x8080808080808080ULL;
}

/* 1-way direct-mapped L1/L2 lookup for NUL-free pieces of length 2..8 (bijective key8, 1 compare, branchless emit). */
static inline int32_t *emit_sp_fc(
    const BpeModel *m, const uint8_t *ptr, size_t len, uint64_t k, SpThreadCaches *sc, int32_t *op
) {
    SpFastSlot *sl = &sc->fc[sp_fc_index(k)];
    if (__builtin_expect(sl->key8 == k, 1)) {
        op[0] = sl->id0;
        op[1] = sl->id1;
        return op + 1 + (sl->id1 >= 0);
    }
    return hot_emit_sp_fc_miss(m, ptr, len, k, sl, sc, op);
}

/* 1-way 32B-aligned lookup for NUL-free pieces of length 9..16 (holds 1, 2, or 3 tokens branchlessly). */
static inline int32_t *emit_sp_flc(
    const BpeModel *m, const uint8_t *ptr, size_t len, uint64_t k0, uint64_t k1, SpThreadCaches *sc, int32_t *op
) {
    SpLongSlot *sl = &sc->flc[sp_flc_index(k0, k1)];
    if (__builtin_expect(sl->k0 == k0 && sl->k1 == k1, 1)) {
        op[0] = sl->id0;
        op[1] = sl->id1;
        op[2] = sl->id2;
        return op + sl->n;
    }
    return hot_emit_sp_flc_miss(m, ptr, len, k0, k1, sl, sc, op);
}

static inline int32_t *emit_sp_piece_fast(
    const BpeModel *m, const uint8_t *ptr, size_t len, const uint8_t *doc_end, SpThreadCaches *sc, int32_t *op
) {
    if (__builtin_expect(len >= 2 && len <= 8, 1)) {
        if (__builtin_expect(ptr[len - 1] != 0, 1)) {
            uint64_t k = load_le_small_safe(ptr, len, doc_end);
            return emit_sp_fc(m, ptr, len, k, sc, op);
        }
        return hot_emit_sp_long_piece(m, ptr, len, sc, op);
    }
    if (__builtin_expect(len <= 16, 1)) {
        if (len == 1) {
            uint8_t b = ptr[0];
            if (__builtin_expect(b < 0x80, 1)) {
                int32_t id = m->sp_ascii_to_id[b];
                *op++ = (id >= 0) ? id : m->byte_to_id[b];
                return op;
            }
            return hot_emit_sp_long_piece(m, ptr, 1, sc, op);
        }
        if (len == 0) return op;
        if (__builtin_expect(ptr[len - 1] != 0, 1)) {
            uint64_t k0;
            memcpy(&k0, ptr, 8);
            uint64_t k1 = load_le_small_safe(ptr + 8, len - 8, doc_end);
            return emit_sp_flc(m, ptr, len, k0, k1, sc, op);
        }
        return hot_emit_sp_long_piece(m, ptr, len, sc, op);
    }
    return hot_emit_sp_long_piece(m, ptr, len, sc, op);
}

/* Single-pass SentencePiece exact-boundary scanner + added-literal check + L1/L2 cached BPE encode. */
int bpe_encode_doc_sp_fused(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    SpThreadCaches *sc,
    int32_t *op_start,
    size_t *out_written
) {
    const uint8_t *s_end = s + len;
    const size_t safe_end = (len >= 16) ? (len - 16) : 0;
    const bool has_sab = m->added_count > 0;
    const uint8_t sab = has_sab ? (uint8_t)m->single_added_byte : 0;
    const bool let_iso = m->sp_letter_isolated_ascii;
    const int32_t *punct_sp = m->sp_punct_space_id;
    SpFastSlot *const fc = sc->fc;
    SpLongSlot *const flc = sc->flc;

    int32_t *op = op_start;
    size_t i = 0;

    while (i < len) {
        uint8_t b0 = s[i];
        if (__builtin_expect(b0 < 0x80, 1)) {
            /* Fast path 1 (~75% of all pieces): ' ' + ASCII letters with zero-bounds-check SWAR & inline chaining. */
            if (__builtin_expect(let_iso && b0 == ' ' && i + 1 < len && is_ascii_letter(s[i + 1]), 1)) {
                if (__builtin_expect(i < safe_end, 1)) {
                sp_fp1_fast:
                    {
                        uint64_t w;
                        memcpy(&w, s + i, 8);
                        uint64_t nl = sp_swar_non_ascii_letter_mask(w) >> 8;
                        if (__builtin_expect(nl != 0, 1)) {
                            size_t plen = 1u + (size_t)(__builtin_ctzll(nl) >> 3);
                            size_t cur = i + plen;
                            uint8_t nb = (uint8_t)(w >> (plen << 3));
                            if (__builtin_expect(nb < 0x80, 1)) {
                                uint64_t k = w & (UINT64_MAX >> (64u - (unsigned)(plen << 3)));
                                SpFastSlot *sl = &fc[sp_fc_index(k)];
                                if (__builtin_expect(sl->key8 == k, 1)) {
                                    op[0] = sl->id0;
                                    op[1] = sl->id1;
                                    op += 1 + (sl->id1 >= 0);
                                } else {
                                    op = hot_emit_sp_fc_miss(m, s + i, plen, k, sl, sc, op);
                                }
                                if (__builtin_expect(nb == ' ', 1)) {
                                    if (__builtin_expect(cur < safe_end && is_ascii_letter(s[cur + 1]), 1)) {
                                        i = cur;
                                        goto sp_fp1_fast;
                                    }
                                    i = cur;
                                    continue;
                                }
                                int32_t pid = punct_sp[nb];
                                if (pid >= 0 && cur + 1 < safe_end && s[cur + 1] == ' ' && is_ascii_letter(s[cur + 2])) {
                                    *op++ = pid;
                                    i = cur + 1;
                                    goto sp_fp1_fast;
                                }
                                i = cur;
                                continue;
                            }
                            goto general_from_cur_ascii;
                        }
                        /* Bytes i+1..i+7 are all ASCII letters; safe_end guarantees i+16 <= len. */
                        uint64_t w2;
                        memcpy(&w2, s + i + 8, 8);
                        uint64_t nl2 = sp_swar_non_ascii_letter_mask(w2);
                        if (__builtin_expect(nl2 != 0, 1)) {
                            size_t tail = (size_t)(__builtin_ctzll(nl2) >> 3);
                            size_t cur = i + 8u + tail;
                            uint8_t nb = (uint8_t)(w2 >> (tail << 3));
                            if (__builtin_expect(nb < 0x80, 1)) {
                                if (tail == 0) {
                                    SpFastSlot *sl = &fc[sp_fc_index(w)];
                                    if (__builtin_expect(sl->key8 == w, 1)) {
                                        op[0] = sl->id0;
                                        op[1] = sl->id1;
                                        op += 1 + (sl->id1 >= 0);
                                    } else {
                                        op = hot_emit_sp_fc_miss(m, s + i, 8, w, sl, sc, op);
                                    }
                                } else {
                                    uint64_t k1 = w2 & (UINT64_MAX >> (64u - (unsigned)(tail << 3)));
                                    SpLongSlot *sl = &flc[sp_flc_index(w, k1)];
                                    if (__builtin_expect(sl->k0 == w && sl->k1 == k1, 1)) {
                                        op[0] = sl->id0;
                                        op[1] = sl->id1;
                                        op[2] = sl->id2;
                                        op += sl->n;
                                    } else {
                                        op = hot_emit_sp_flc_miss(m, s + i, 8u + tail, w, k1, sl, sc, op);
                                    }
                                }
                                if (__builtin_expect(nb == ' ', 1)) {
                                    if (__builtin_expect(cur < safe_end && is_ascii_letter(s[cur + 1]), 1)) {
                                        i = cur;
                                        goto sp_fp1_fast;
                                    }
                                    i = cur;
                                    continue;
                                }
                                int32_t pid = punct_sp[nb];
                                if (pid >= 0 && cur + 1 < safe_end && s[cur + 1] == ' ' && is_ascii_letter(s[cur + 2])) {
                                    *op++ = pid;
                                    i = cur + 1;
                                    goto sp_fp1_fast;
                                }
                                i = cur;
                                continue;
                            }
                            goto general_from_cur_ascii;
                        }
                        size_t cur = i + 16u;
                        while (cur < len && is_ascii_letter(s[cur])) ++cur;
                        if (__builtin_expect(cur == len || s[cur] < 0x80, 1)) {
                            size_t plen = cur - i;
                            if (plen == 16) op = emit_sp_flc(m, s + i, 16, w, w2, sc, op);
                            else op = hot_emit_sp_long_piece(m, s + i, plen, sc, op);
                            i = cur;
                            continue;
                        }
                        goto general_from_cur_ascii;
                    }
                }
                size_t cur = i + 2;
                while (cur < len && is_ascii_letter(s[cur])) ++cur;
                if (__builtin_expect(cur == len || s[cur] < 0x80, 1)) {
                    op = emit_sp_piece_fast(m, s + i, cur - i, s_end, sc, op);
                    i = cur;
                    continue;
                }
                goto general_from_cur_ascii;
            }

            /* Fast path 2: ASCII letter run (after punctuation, newline, digit, or start of doc). */
            if (let_iso && is_ascii_letter(b0)) {
                if (__builtin_expect(i < safe_end, 1)) {
                    uint64_t w;
                    memcpy(&w, s + i, 8);
                    uint64_t nl = sp_swar_non_ascii_letter_mask(w);
                    if (__builtin_expect(nl != 0, 1)) {
                        size_t plen = (size_t)(__builtin_ctzll(nl) >> 3);
                        size_t cur = i + plen;
                        uint8_t nb = (uint8_t)(w >> (plen << 3));
                        if (__builtin_expect(nb < 0x80, 1)) {
                            if (plen >= 2) {
                                uint64_t k = w & (UINT64_MAX >> (64u - (unsigned)(plen << 3)));
                                op = emit_sp_fc(m, s + i, plen, k, sc, op);
                            } else {
                                *op++ = m->sp_ascii_to_id[b0];
                            }
                            if (__builtin_expect(nb == ' ' && cur < safe_end && is_ascii_letter(s[cur + 1]), 1)) {
                                i = cur;
                                goto sp_fp1_fast;
                            }
                            i = cur;
                            continue;
                        }
                        goto general_from_cur_ascii;
                    }
                    uint64_t w2;
                    memcpy(&w2, s + i + 8, 8);
                    uint64_t nl2 = sp_swar_non_ascii_letter_mask(w2);
                    if (__builtin_expect(nl2 != 0, 1)) {
                        size_t tail = (size_t)(__builtin_ctzll(nl2) >> 3);
                        size_t cur = i + 8u + tail;
                        uint8_t nb = (uint8_t)(w2 >> (tail << 3));
                        if (__builtin_expect(nb < 0x80, 1)) {
                            if (tail == 0) {
                                op = emit_sp_fc(m, s + i, 8, w, sc, op);
                            } else {
                                uint64_t k1 = w2 & (UINT64_MAX >> (64u - (unsigned)(tail << 3)));
                                op = emit_sp_flc(m, s + i, 8u + tail, w, k1, sc, op);
                            }
                            if (__builtin_expect(nb == ' ' && cur < safe_end && is_ascii_letter(s[cur + 1]), 1)) {
                                i = cur;
                                goto sp_fp1_fast;
                            }
                            i = cur;
                            continue;
                        }
                        goto general_from_cur_ascii;
                    }
                    size_t cur = i + 16u;
                    while (cur < len && is_ascii_letter(s[cur])) ++cur;
                    if (__builtin_expect(cur == len || s[cur] < 0x80, 1)) {
                        size_t plen = cur - i;
                        if (plen == 16) op = emit_sp_flc(m, s + i, 16, w, w2, sc, op);
                        else op = hot_emit_sp_long_piece(m, s + i, plen, sc, op);
                        i = cur;
                        continue;
                    }
                    goto general_from_cur_ascii;
                }
                size_t cur = i + 1;
                while (cur < len && is_ascii_letter(s[cur])) ++cur;
                if (__builtin_expect(cur == len || s[cur] < 0x80, 1)) {
                    op = emit_sp_piece_fast(m, s + i, cur - i, s_end, sc, op);
                    i = cur;
                    continue;
                }
                goto general_from_cur_ascii;
            }

            /* Fast path 3: 100% isolated ASCII byte (e.g. digits '0'..'9', '\r', control chars). */
            int32_t iso_id = m->sp_isolated_ascii_id[b0];
            if (iso_id >= 0) {
                *op++ = iso_id;
                ++i;
                continue;
            }

            /* Added-literal check on the single added first byte (e.g. '<' in Gemma 4). */
            if (__builtin_expect(has_sab && b0 == sab && match_added_at(m, s, len, i), 0)) return 1;

            /* Fast path 4: self-only ASCII runs (e.g. '\n'+, '\t'+). */
            if (m->sp_self_only_ascii[b0]) {
                size_t cur = i + 1;
                while (cur < len && s[cur] == b0) ++cur;
                if (cur == i + 1) {
                    *op++ = m->sp_ascii_to_id[b0];
                } else {
                    op = emit_sp_piece_fast(m, s + i, cur - i, s_end, sc, op);
                }
                i = cur;
                continue;
            }

            /* Fast path 5: single punctuation / non-merging byte (e.g. ', ', '. ', ') ', '(word', "'s"). */
            if (__builtin_expect(i + 1 < len, 1)) {
                uint8_t b1 = s[i + 1];
                if (__builtin_expect(b1 < 0x80 && !m->sp_can_merge[b0][b1], 1)) {
                    int32_t id = m->sp_ascii_to_id[b0];
                    *op++ = (id >= 0) ? id : m->byte_to_id[b0];
                    ++i;
                    continue;
                }
            } else {
                int32_t id = m->sp_ascii_to_id[b0];
                *op++ = (id >= 0) ? id : m->byte_to_id[b0];
                ++i;
                continue;
            }

            /* General exact-boundary scan starting from ASCII b0. */
            {
                size_t cur = i + 1;
                uint8_t prev_sym = b0;
                while (cur < len) {
                    uint8_t nb = s[cur];
                    if (__builtin_expect(nb < 0x80, 1)) {
                        if (!m->sp_can_merge[prev_sym][nb]) break;
                        if (__builtin_expect(has_sab && nb == sab && match_added_at(m, s, len, cur), 0)) return 1;
                        prev_sym = nb;
                        ++cur;
                    } else {
                        if (!m->sp_can_merge[prev_sym][128]) break;
                        uint32_t cp = 0;
                        cur += decode_utf8(s + cur, len - cur, &cp);
                        prev_sym = 128;
                    }
                }
                op = emit_sp_piece_fast(m, s + i, cur - i, s_end, sc, op);
                i = cur;
                continue;
            }

        general_from_cur_ascii:
            {
                size_t cur = i + 1;
                while (cur < len && s[cur] < 0x80 && is_ascii_letter(s[cur])) ++cur;
                uint8_t prev_sym = s[cur - 1];
                while (cur < len) {
                    uint8_t nb = s[cur];
                    if (nb < 0x80) {
                        if (!m->sp_can_merge[prev_sym][nb]) break;
                        if (__builtin_expect(has_sab && nb == sab && match_added_at(m, s, len, cur), 0)) return 1;
                        prev_sym = nb;
                        ++cur;
                    } else {
                        if (!m->sp_can_merge[prev_sym][128]) break;
                        uint32_t cp = 0;
                        cur += decode_utf8(s + cur, len - cur, &cp);
                        prev_sym = 128;
                    }
                }
                op = emit_sp_piece_fast(m, s + i, cur - i, s_end, sc, op);
                i = cur;
                continue;
            }
        } else {
            uint32_t cp = 0;
            size_t cur = i + decode_utf8(s + i, len - i, &cp);
            uint8_t prev_sym = 128;
            while (cur < len) {
                uint8_t nb = s[cur];
                if (nb < 0x80) {
                    if (!m->sp_can_merge[prev_sym][nb]) break;
                    if (__builtin_expect(has_sab && nb == sab && match_added_at(m, s, len, cur), 0)) return 1;
                    prev_sym = nb;
                    ++cur;
                } else {
                    if (!m->sp_can_merge[prev_sym][128]) break;
                    cur += decode_utf8(s + cur, len - cur, &cp);
                    prev_sym = 128;
                }
            }
            op = emit_sp_piece_fast(m, s + i, cur - i, s_end, sc, op);
            i = cur;
        }
    }

    *out_written = (size_t)(op - op_start);
    return 0;
}
