// =============================================================
//  auth_host.cpp
//  Host 端认证层实现
// =============================================================
#include "auth_host.h"
#include "crypto_host.h"

bool host_verify_sha256(const uint8_t* input, uint32_t input_len,
                        const uint8_t* expected)
{
    uint8_t computed[SHA256_OUTPUT_LEN_BYTES];
    host_sha256(input, input_len, computed);
    for (uint32_t i = 0; i < SHA256_OUTPUT_LEN_BYTES; ++i) {
        if (computed[i] != expected[i]) return false;
    }
    return true;
}

void host_derive_hash_chain(const uint8_t* host_pub, uint32_t host_pub_len,
                            uint8_t        Hn2[SHA256_OUTPUT_LEN_BYTES],
                            uint8_t        Hn3[SHA256_OUTPUT_LEN_BYTES])
{
    // Hn2 = SHA256(host_pub)
    host_sha256(host_pub, host_pub_len, Hn2);
    // Hn3 = SHA256(Hn2)
    host_sha256(Hn2, SHA256_OUTPUT_LEN_BYTES, Hn3);
}

void host_hmac_with_checksum(uint32_t checksum,
                             const uint8_t* data, uint32_t data_len,
                             uint8_t        out[HMAC_OUTPUT_LEN_BYTES])
{
    host_hmac_sha256((const uint8_t*)&checksum, sizeof(checksum),
                     data, data_len, out);
}

void host_hmac_with_key32(const uint8_t  key[SHA256_OUTPUT_LEN_BYTES],
                          const uint8_t* data, uint32_t data_len,
                          uint8_t        out[HMAC_OUTPUT_LEN_BYTES])
{
    host_hmac_sha256(key, SHA256_OUTPUT_LEN_BYTES,
                     data, data_len, out);
}
