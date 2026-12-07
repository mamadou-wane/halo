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
