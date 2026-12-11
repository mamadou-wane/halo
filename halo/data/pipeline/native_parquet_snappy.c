/* Hot Snappy, RLE u32, and definition-level decoders (-O1). */
#include "native_parquet_internal.h"

bool pq_snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_len) {
    size_t spos = 0;
    uint64_t ulen = 0;
    if (!rd_varint(src, src_len, &spos, &ulen) || ulen != dst_len) return false;
    const uint8_t *sp = src + spos;
    const uint8_t *send = src + src_len;
    uint8_t *dp = dst;
    uint8_t *dend = dst + dst_len;

    const uint8_t *sfast = (send - sp >= 36) ? (send - 36) : sp;
    uint8_t *dfast = (dend - dp >= 36) ? (dend - 36) : dp;

    /* Hot fast loop: guaranteed >=36 src bytes and >=36 dst bytes available before each tag. */
    while (sp < sfast && dp < dfast) {
        uint8_t tag = *sp++;
        uint8_t kind = tag & 3u;
        if (kind == 0) {
            size_t len = (size_t)(tag >> 2);
            if (__builtin_expect(len < 16, 1)) {
                ++len;
                memcpy(dp, sp, 16);
                sp += len;
                dp += len;
                continue;
            }
            if (len < 32) {
                ++len;
                memcpy(dp, sp, 16);
                memcpy(dp + 16, sp + 16, 16);
                sp += len;
                dp += len;
                continue;
            }
            if (len < 60) {
                ++len;
            } else {
                size_t extra = len - 59;
                if ((size_t)(send - sp) < extra) return false;
                len = 0;
                for (size_t k = 0; k < extra; ++k) len |= ((size_t)sp[k]) << (8u * k);
                sp += extra;
                ++len;
            }
            if ((size_t)(send - sp) < len || (size_t)(dend - dp) < len) return false;
            memcpy(dp, sp, len);
            sp += len;
            dp += len;
        } else if (kind == 1) {
            size_t len = (size_t)(((tag >> 2) & 7u) + 4u);
            size_t off = (((size_t)(tag & 0xE0u)) << 3) | (size_t)(*sp++);
            if (__builtin_expect(off == 0 || off > (size_t)(dp - dst), 0)) return false;
            if (__builtin_expect(off >= 16, 1)) {
                memcpy(dp, dp - off, 16);
                dp += len;
            } else if (off >= 8) {
                const uint8_t *cp = dp - off;
                memcpy(dp, cp, 8);
                if (len > 8) memcpy(dp + 8, cp + 8, 8);
                dp += len;
            } else {
                for (size_t k = 0; k < len; ++k) dp[k] = dp[k - off];
                dp += len;
            }
        } else if (kind == 2) {
            size_t len = (size_t)((tag >> 2) + 1u);
            size_t off = (size_t)rd_le16(sp);
            sp += 2;
            if (__builtin_expect(off == 0 || off > (size_t)(dp - dst) || (size_t)(dend - dp) < len, 0)) return false;
            if (__builtin_expect(off >= 16 && len <= 16, 1)) {
                memcpy(dp, dp - off, 16);
                dp += len;
            } else if (off >= 16 && len <= 32) {
                const uint8_t *cp = dp - off;
                memcpy(dp, cp, 16);
                memcpy(dp + 16, cp + 16, 16);
                dp += len;
            } else if (off >= 8 && (size_t)(dend - dp) >= len + 8) {
                uint8_t *target = dp + len;
                while (dp < target) {
                    memcpy(dp, dp - off, 8);
                    dp += 8;
                }
                dp = target;
            } else if (off >= len) {
                memcpy(dp, dp - off, len);
                dp += len;
            } else {
                for (size_t k = 0; k < len; ++k) dp[k] = dp[k - off];
                dp += len;
            }
        } else {
            size_t len = (size_t)((tag >> 2) + 1u);
            size_t off = (size_t)rd_le32(sp);
            sp += 4;
            if (off == 0 || off > (size_t)(dp - dst) || (size_t)(dend - dp) < len) return false;
            if (off >= len) {
                memcpy(dp, dp - off, len);
                dp += len;
            } else {
                for (size_t k = 0; k < len; ++k) dp[k] = dp[k - off];
                dp += len;
            }
        }
    }

    /* Exact tail loop with strict per-op bounds checking. */
    while (sp < send) {
        uint8_t tag = *sp++;
        uint8_t kind = tag & 3u;
        if (kind == 0) {
            size_t len = (size_t)(tag >> 2);
            if (len < 60) {
                ++len;
            } else {
                size_t extra = len - 59;
                if ((size_t)(send - sp) < extra) return false;
                len = 0;
                for (size_t k = 0; k < extra; ++k) len |= ((size_t)sp[k]) << (8u * k);
                sp += extra;
                ++len;
            }
            if ((size_t)(send - sp) < len || (size_t)(dend - dp) < len) return false;
            memcpy(dp, sp, len);
            sp += len;
            dp += len;
        } else {
            size_t len, off;
            if (kind == 1) {
                if (sp >= send) return false;
                len = (size_t)(((tag >> 2) & 7u) + 4u);
                off = (((size_t)(tag & 0xE0u)) << 3) | (size_t)(*sp++);
            } else if (kind == 2) {
                if ((size_t)(send - sp) < 2) return false;
                len = (size_t)((tag >> 2) + 1u);
                off = (size_t)rd_le16(sp);
                sp += 2;
            } else {
                if ((size_t)(send - sp) < 4) return false;
                len = (size_t)((tag >> 2) + 1u);
                off = (size_t)rd_le32(sp);
                sp += 4;
            }
            if (off == 0 || off > (size_t)(dp - dst) || (size_t)(dend - dp) < len) return false;
            if (off >= len) {
                memcpy(dp, dp - off, len);
                dp += len;
            } else if (off >= 8 && (size_t)(dend - dp) >= len + 8) {
                uint8_t *target = dp + len;
                while (dp < target) {
                    memcpy(dp, dp - off, 8);
                    dp += 8;
                }
                dp = target;
            } else {
                for (size_t k = 0; k < len; ++k) dp[k] = dp[k - off];
                dp += len;
            }
        }
    }
    return dp == dend;
}

/* Decode Parquet RLE/bit-packed hybrid stream of ``count`` unsigned values of ``bit_width`` bits (1..32). */
bool pq_decode_rle_u32(
    const uint8_t *buf, size_t len, uint32_t bit_width, int32_t count, uint32_t *out, uint32_t max_val
) {
    if (bit_width == 0) {
        if (count > 0 && max_val == 0) return false;
        memset(out, 0, (size_t)count * sizeof(uint32_t));
        return true;
    }
    if (bit_width > 32) return false;
    size_t pos = 0;
    int32_t produced = 0;
    uint32_t rle_bytes = (bit_width + 7u) >> 3;
    uint64_t mask = (bit_width == 32) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);

    while (produced < count) {
        uint64_t hdr = 0;
        if (!rd_varint(buf, len, &pos, &hdr)) return false;
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if (pos + rle_bytes > len) return false;
            uint32_t val = 0;
            for (uint32_t k = 0; k < rle_bytes; ++k) val |= ((uint32_t)buf[pos + k]) << (8u * k);
            pos += rle_bytes;
            if (val >= max_val) return false;
            int32_t take = (run > (uint64_t)(count - produced)) ? (count - produced) : (int32_t)run;
            for (int32_t i = 0; i < take; ++i) out[produced + i] = val;
            produced += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups > (len - pos) / bit_width) return false;
            size_t total_vals = (size_t)groups * 8u;
            size_t need = (size_t)(count - produced);
            size_t emit = total_vals < need ? total_vals : need;
            uint64_t bitbuf = 0;
            unsigned bits = 0;
            const uint8_t *p = buf + pos;
            const uint8_t *pend = p + (size_t)groups * bit_width;
            for (size_t i = 0; i < emit; ++i) {
                while (bits < bit_width && p < pend) {
                    bitbuf |= ((uint64_t)(*p++)) << bits;
                    bits += 8;
                }
                uint32_t val = (uint32_t)(bitbuf & mask);
                bitbuf >>= bit_width;
                bits -= bit_width;
                if (val >= max_val) return false;
                out[produced++] = val;
            }
            pos += (size_t)groups * bit_width;
        }
    }
    return true;
}

/* Decode bit-width-1 definition levels; fast-paths all-1s (0 nulls) without allocating a validity array. */
bool pq_decode_def_levels(
    const uint8_t *buf, size_t len, int32_t count, uint8_t **out_valid, int32_t *out_nulls
) {
    *out_valid = NULL;
    *out_nulls = 0;
    if (count == 0) return true;
    size_t pos = 0;
    uint64_t hdr = 0;
    if (rd_varint(buf, len, &pos, &hdr) && (hdr & 1u) == 0 && (hdr >> 1) >= (uint64_t)count && pos < len &&
        buf[pos] == 1u) {
        return true;
    }
    uint8_t *valid = (uint8_t *)malloc((size_t)count);
    if (!valid) return false;
    pos = 0;
    int32_t produced = 0;
    int32_t nulls = 0;
    while (produced < count) {
        if (!rd_varint(buf, len, &pos, &hdr)) { free(valid); return false; }
        if ((hdr & 1u) == 0) {
            uint64_t run = hdr >> 1;
            if (pos >= len) { free(valid); return false; }
            uint8_t v = buf[pos++];
            if (v > 1u) { free(valid); return false; }
            int32_t take = (run > (uint64_t)(count - produced)) ? (count - produced) : (int32_t)run;
            memset(valid + produced, v, (size_t)take);
            if (v == 0) nulls += take;
            produced += take;
        } else {
            uint64_t groups = hdr >> 1;
            if (groups > len - pos) { free(valid); return false; }
            for (uint64_t g = 0; g < groups && produced < count; ++g) {
                uint8_t byte = buf[pos + g];
                int32_t rem = count - produced;
                int32_t lim = rem < 8 ? rem : 8;
                for (int32_t b = 0; b < lim; ++b) {
                    uint8_t bit = (byte >> b) & 1u;
                    valid[produced++] = bit;
                    nulls += (1 - bit);
                }
            }
            pos += (size_t)groups;
        }
    }
    if (nulls == 0) {
        free(valid);
        return true;
    }
    *out_valid = valid;
    *out_nulls = nulls;
    return true;
}

