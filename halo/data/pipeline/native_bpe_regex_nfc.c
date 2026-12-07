/* Cold non-ASCII / lazy UAX #15 NFC checked helpers (-O0). */
#include "native_bpe_internal.h"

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
