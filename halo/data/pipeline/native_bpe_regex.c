/* Native C11 pre-tokenizer regex matchers and exact UAX #15 NFC / added-literal scanner. */
#include "native_bpe_internal.h"

/* Contraction matchers. */
static inline size_t match_contraction_ci(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline int doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc) {
    bool do_nfc = check_nfc && m->needs_nfc;
    if (!do_nfc && m->single_added_byte >= 0) {
        return has_added_from(m, s, len, 0) ? 1 : 0;
    }
    if (do_nfc && m->single_added_byte >= 0) {
        uint64_t needle = (uint64_t)(uint8_t)m->single_added_byte * 0x0101010101010101ULL;
        size_t i = 0;
        int32_t last_starter = -1;
        bool last_decomp = false;
        uint8_t last_ccc = 0;
        while (i < len) {
            while (i + 8 <= len) {
                uint64_t w;
                memcpy(&w, s + i, 8);
                uint64_t x = w ^ needle;
                if (((w & 0x8080808080808080ULL) == 0) &&
                    ((((x - 0x0101010101010101ULL) & ~x) & 0x8080808080808080ULL) == 0)) {
                    last_starter = (int32_t)s[i + 7];
                    last_decomp = false;
                    last_ccc = 0;
                    i += 8;
                    continue;
                }
                break;
            }
            if (i >= len) break;
            uint8_t b = s[i];
            if (b < 0x80) {
                last_starter = (int32_t)b;
                last_decomp = false;
                last_ccc = 0;
                if (b == (uint8_t)m->single_added_byte && match_added_at(m, s, len, i)) return 1;
                ++i;
            } else {
                uint32_t cp = 0;
                i += decode_utf8(s + i, len - i, &cp);
                uint8_t raw = cp_raw(m, cp);
                if (raw & FLAG_UNASSIGNED_PY) return has_added_from(m, s, len, i) ? 1 : 3;
                if (!nfc_step_check(m, cp, raw, &last_starter, &last_decomp, &last_ccc)) {
                    return fallback_reason_tail(m, s, len, i, true);
                }
            }
        }
        return 0;
    }
    if (m->added_count > 0 || do_nfc) {
        size_t i = 0;
        int32_t last_starter = -1;
        bool last_decomp = false;
        uint8_t last_ccc = 0;
        while (i < len) {
            uint8_t b = s[i];
            uint8_t f = m->scan_flag[b];
            if (f == 0) {
                last_starter = (int32_t)b;
                last_decomp = false;
                last_ccc = 0;
                ++i;
                continue;
            }
            if ((f & 1) && match_added_at(m, s, len, i)) return 1;
            if (do_nfc && (f & 2)) {
                uint32_t cp = 0;
                i += decode_utf8(s + i, len - i, &cp);
                uint8_t raw = cp_raw(m, cp);
                if (raw & FLAG_UNASSIGNED_PY) return has_added_from(m, s, len, i) ? 1 : 3;
                if (!nfc_step_check(m, cp, raw, &last_starter, &last_decomp, &last_ccc)) {
                    return fallback_reason_tail(m, s, len, i, true);
                }
            } else {
                last_starter = (int32_t)b;
                last_decomp = false;
                last_ccc = 0;
                ++i;
            }
        }
    }
    return 0;
}

static inline size_t consume_letters(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (!is_ascii_letter(b)) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_letter(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t consume_not_s_l_n(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_OTHER) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_not_s_l_n(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t match_ws_cl_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    size_t cur = i, last_rn_end = i, prev_ws_start = i;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_SPACE) break;
            prev_ws_start = cur;
            ++cur;
            if (b == '\r' || b == '\n') last_rn_end = cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (cp_class(m, cp) != C_SPACE) break;
            prev_ws_start = cur;
            cur += step;
        }
    }
    if (last_rn_end > i) return last_rn_end;
    if (cur < len && prev_ws_start > i) return prev_ws_start;
    return cur;
}

static inline size_t next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint8_t b0 = s[i];
    if (b0 < 0x80) {
        if (b0 == ' ' && i + 1 < len && is_ascii_letter(s[i + 1])) {
            return consume_letters(m, s, len, i + 2);
        }
        uint8_t c0 = ASCII_CLASS[b0];
        if (c0 >= C_LU) return consume_letters(m, s, len, i + 1);
        if (b0 == '\'') {
            size_t clen = match_contraction_ci(s + i, len - i);
            if (clen) return i + clen;
        }
        if (c0 == C_NUM) return i + 1;
        if (b0 != '\r' && b0 != '\n' && i + 1 < len) {
            uint8_t b1 = s[i + 1];
            if (b1 < 0x80) {
                if (is_ascii_letter(b1)) return consume_letters(m, s, len, i + 2);
            } else {
                uint32_t cp1 = 0;
                size_t n1 = i + 1 + decode_utf8(s + i + 1, len - (i + 1), &cp1);
                if (is_letter(cp_class(m, cp1))) return consume_letters(m, s, len, n1);
            }
        }
        if (b0 == ' ' && i + 1 < len) {
            uint8_t b1 = s[i + 1];
            if (b1 < 0x80) {
                if (ASCII_CLASS[b1] == C_OTHER) {
                    size_t cur = consume_not_s_l_n(m, s, len, i + 2);
                    while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                    return cur;
                }
            } else {
                uint32_t cp1 = 0;
                size_t n1 = i + 1 + decode_utf8(s + i + 1, len - (i + 1), &cp1);
                if (is_not_s_l_n(cp_class(m, cp1))) {
                    size_t cur = consume_not_s_l_n(m, s, len, n1);
                    while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                    return cur;
                }
            }
        }
        if (c0 == C_OTHER) {
            size_t cur = consume_not_s_l_n(m, s, len, i + 1);
            while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
            return cur;
        }
        return match_ws_cl_o200k(m, s, len, i);
    }
    uint32_t cp0 = 0;
    size_t n0 = i + decode_utf8(s + i, len - i, &cp0);
    uint8_t c0 = cp_class(m, cp0);
    if (is_letter(c0)) return consume_letters(m, s, len, n0);
    if (c0 == C_NUM) return n0;
    if (is_not_rn_l_n(cp0, c0) && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        if (is_letter(cp_class(m, cp1))) return consume_letters(m, s, len, n1);
    }
    if (is_not_s_l_n(c0)) {
        size_t cur = consume_not_s_l_n(m, s, len, n0);
        while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
        return cur;
    }
    return match_ws_cl_o200k(m, s, len, i);
}

int bpe_doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc) {
    return doc_needs_fallback(m, s, len, check_nfc);
}

size_t bpe_next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    return next_piece_cl100k(m, s, len, i);
}

/* Cold checked UTF-8/punctuation helpers called by fused cl100k encoder (hidden visibility). */
int bpe_check_utf8_nfc(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    size_t cp_start,
    size_t cp_end,
    uint32_t cp,
    uint8_t raw,
    bool do_nfc,
    LazyNfcState *st
) {
    if (!do_nfc) return 0;
    if (st->non_ascii_end != cp_start) {
        st->last_starter = (cp_start > 0) ? (int32_t)s[cp_start - 1] : -1;
        st->last_decomp = false;
        st->last_ccc = 0;
    }
    st->non_ascii_end = cp_end;
    if (__builtin_expect((raw & FLAG_UNASSIGNED_PY) != 0, 0)) {
        return has_added_from(m, s, len, cp_end) ? 1 : 3;
    }
    if (__builtin_expect(!nfc_step_check(m, cp, raw, &st->last_starter, &st->last_decomp, &st->last_ccc), 0)) {
        return fallback_reason_tail(m, s, len, cp_end, true);
    }
    return 0;
}

int bpe_consume_letters_checked(
    const BpeModel *m, const uint8_t *s, size_t len, size_t *cur_ptr, bool do_nfc, LazyNfcState *st
) {
    size_t cur = *cur_ptr;
    while (cur < len) {
        uint8_t b = s[cur];
        if (__builtin_expect(b < 0x80, 1)) {
            if (!is_ascii_letter(b)) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            uint8_t raw = cp_raw(m, cp);
            if (!is_letter(raw & 0x0Fu)) break;
            int fb = bpe_check_utf8_nfc(m, s, len, cur, cur + step, cp, raw, do_nfc, st);
            cur += step;
            if (fb) return fb;
        }
    }
    *cur_ptr = cur;
    return 0;
}

int bpe_consume_not_s_l_n_checked(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    size_t *cur_ptr,
    bool has_sab,
    uint8_t sab,
    bool do_nfc,
    LazyNfcState *st
) {
    size_t cur = *cur_ptr;
    while (cur < len) {
        uint8_t b = s[cur];
        if (__builtin_expect(b < 0x80, 1)) {
            if (ASCII_CLASS[b] != C_OTHER) break;
            if (__builtin_expect(has_sab && b == sab && match_added_at(m, s, len, cur), 0)) return 1;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            uint8_t raw = cp_raw(m, cp);
            if (!is_not_s_l_n(raw & 0x0Fu)) break;
            int fb = bpe_check_utf8_nfc(m, s, len, cur, cur + step, cp, raw, do_nfc, st);
            cur += step;
            if (fb) return fb;
        }
    }
    *cur_ptr = cur;
    return 0;
}

int bpe_check_span_nfc(
    const BpeModel *m, const uint8_t *s, size_t len, size_t start, size_t end, bool do_nfc, LazyNfcState *st
) {
    size_t p = start;
    while (p < end) {
        if (s[p] < 0x80) {
            ++p;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + p, len - p, &cp);
            uint8_t raw = cp_raw(m, cp);
            int fb = bpe_check_utf8_nfc(m, s, len, p, p + step, cp, raw, do_nfc, st);
            p += step;
            if (fb) return fb;
        }
    }
    return 0;
}

int bpe_next_piece_cl100k_nonascii(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    size_t i,
    bool has_sab,
    uint8_t sab,
    bool do_nfc,
    LazyNfcState *st,
    size_t *out_end
) {
    uint32_t cp0 = 0;
    size_t step0 = decode_utf8(s + i, len - i, &cp0);
    uint8_t raw0 = cp_raw(m, cp0);
    uint8_t c0 = raw0 & 0x0Fu;
    size_t n0 = i + step0;
    int fb0 = bpe_check_utf8_nfc(m, s, len, i, n0, cp0, raw0, do_nfc, st);
    if (fb0) return fb0;

    if (is_letter(c0)) {
        size_t cur = n0;
        int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, st);
        if (fb) return fb;
        *out_end = cur;
        return 0;
    }
    if (c0 == C_NUM) {
        *out_end = n0;
        return 0;
    }
    if (is_not_rn_l_n(cp0, c0) && n0 < len) {
        uint8_t b1 = s[n0];
        if (b1 < 0x80) {
            if (is_ascii_letter(b1)) {
                size_t cur = n0 + 1;
                while (cur < len && is_ascii_letter(s[cur])) ++cur;
                if (cur < len && s[cur] >= 0x80) {
                    int fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, st);
                    if (fb) return fb;
                }
                *out_end = cur;
                return 0;
            }
        } else {
            uint32_t cp1 = 0;
            size_t step1 = decode_utf8(s + n0, len - n0, &cp1);
            uint8_t raw1 = cp_raw(m, cp1);
            if (is_letter(raw1 & 0x0Fu)) {
                size_t cur = n0 + step1;
                int fb = bpe_check_utf8_nfc(m, s, len, n0, cur, cp1, raw1, do_nfc, st);
                if (fb) return fb;
                fb = bpe_consume_letters_checked(m, s, len, &cur, do_nfc, st);
                if (fb) return fb;
                *out_end = cur;
                return 0;
            }
        }
    }
    if (is_not_s_l_n(c0)) {
        size_t cur = n0;
        int fb = bpe_consume_not_s_l_n_checked(m, s, len, &cur, has_sab, sab, do_nfc, st);
        if (fb) return fb;
        while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
        *out_end = cur;
        return 0;
    }
    size_t cur = n0, last_rn_end = i, prev_ws_start = i;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_SPACE) break;
            prev_ws_start = cur;
            ++cur;
            if (b == '\r' || b == '\n') last_rn_end = cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (cp_class(m, cp) != C_SPACE) break;
            prev_ws_start = cur;
            cur += step;
        }
    }
    size_t end = (last_rn_end > i) ? last_rn_end : ((cur < len && prev_ws_start > i) ? prev_ws_start : cur);
    if (end > n0) {
        int fb = bpe_check_span_nfc(m, s, len, n0, end, do_nfc, st);
        if (fb) return fb;
    }
    *out_end = end;
    return 0;
}
