// =============================================================
//  crypto_host.cpp
//  Host 端密码学原语实现
// =============================================================
#include "crypto_host.h"

#include <openssl/sha.h>
#include <openssl/hmac.h>
#include <openssl/rand.h>
#include <openssl/bn.h>
#include <openssl/evp.h>

// =============================================================
//  RNG
// =============================================================
bool host_random_bytes(uint8_t* out, uint32_t len)
{
    return RAND_bytes(out, (int)len) == 1;
}

// =============================================================
//  Hash / HMAC
// =============================================================
void host_sha256(const uint8_t* data, uint32_t len,
                 uint8_t out[SHA256_OUTPUT_LEN_BYTES])
{
    SHA256(data, len, out);
}

void host_hmac_sha256(const uint8_t* key,  uint32_t key_len,
                      const uint8_t* data, uint32_t data_len,
                      uint8_t        out[HMAC_OUTPUT_LEN_BYTES])
{
    unsigned int out_len = HMAC_OUTPUT_LEN_BYTES;
    HMAC(EVP_sha256(), key, (int)key_len, data, data_len, out, &out_len);
}

// =============================================================
//  字节序转换:BE → LE (CGBN wire format),高位补 0
// =============================================================
bool host_be_to_le_padded(const uint8_t* be_in, uint32_t be_len,
                          uint8_t*       le_out, uint32_t le_buf_len)
{
    if (be_len > le_buf_len) return false;

    BIGNUM* bn = BN_bin2bn(be_in, (int)be_len, nullptr);
    if (!bn) return false;

    int written = BN_bn2lebinpad(bn, le_out, (int)le_buf_len);
    BN_free(bn);
    return written == (int)le_buf_len;
}

// =============================================================
//  DH: 生成 keypair
// =============================================================
bool host_dh_generate_keypair(const uint8_t* prime_le, uint32_t prime_len,
                              const uint8_t* gen_le,   uint32_t gen_len,
                              uint8_t        priv_out_le[PRIME_BYTES],
                              uint8_t        pub_out_le [PRIME_BYTES])
{
    bool   ok    = false;
    BIGNUM* p    = BN_lebin2bn(prime_le, (int)prime_len, nullptr);
    BIGNUM* g    = BN_lebin2bn(gen_le,   (int)gen_len,   nullptr);
    BIGNUM* priv = BN_new();
    BIGNUM* pub  = BN_new();
    BN_CTX* ctx  = BN_CTX_new();

    if (!p || !g || !priv || !pub || !ctx) goto done;

    if (!BN_rand_range(priv, p)) goto done;
    if (BN_is_zero(priv) && !BN_one(priv)) goto done;

    if (!BN_mod_exp(pub, g, priv, p, ctx)) goto done;

    if (BN_bn2lebinpad(priv, priv_out_le, PRIME_BYTES) != (int)PRIME_BYTES) goto done;
    if (BN_bn2lebinpad(pub,  pub_out_le,  PRIME_BYTES) != (int)PRIME_BYTES) goto done;

    ok = true;
done:
    BN_free(p);
    BN_free(g);
    BN_clear_free(priv);    // 私钥用 clear_free 避免泄漏到内存
    BN_free(pub);
    BN_CTX_free(ctx);
    return ok;
}

// =============================================================
//  DH: 计算共享密钥
// =============================================================
bool host_dh_compute_shared(const uint8_t* prime_le,      uint32_t prime_len,
                            const uint8_t* device_pub_le, uint32_t dpub_len,
                            const uint8_t* host_priv_le,  uint32_t hpriv_len,
                            uint8_t        shared_out_le[PRIME_BYTES])
{
    bool   ok     = false;
    BIGNUM* p     = BN_lebin2bn(prime_le,      (int)prime_len, nullptr);
    BIGNUM* dpub  = BN_lebin2bn(device_pub_le, (int)dpub_len,  nullptr);
    BIGNUM* hpriv = BN_lebin2bn(host_priv_le,  (int)hpriv_len, nullptr);
    BIGNUM* sh    = BN_new();
    BN_CTX* ctx   = BN_CTX_new();

    if (!p || !dpub || !hpriv || !sh || !ctx) goto done;

    if (!BN_mod_exp(sh, dpub, hpriv, p, ctx)) goto done;

    if (BN_bn2lebinpad(sh, shared_out_le, PRIME_BYTES) != (int)PRIME_BYTES) goto done;

    ok = true;
done:
    BN_free(p);
    BN_free(dpub);
    BN_clear_free(hpriv);
    BN_clear_free(sh);
    BN_CTX_free(ctx);
    return ok;
}

// =============================================================
//  KDF
// =============================================================
void host_derive_aes128_key(const uint8_t* shared_le, uint32_t shared_len,
                            uint8_t        out_key[AES_128_KEY_LENGTH_BYTES])
{
    uint8_t hash_out[SHA256_OUTPUT_LEN_BYTES];
    SHA256(shared_le, shared_len, hash_out);
    memcpy(out_key, hash_out, AES_128_KEY_LENGTH_BYTES);
    OPENSSL_cleanse(hash_out, sizeof(hash_out));
}

// ── 派生独立确认子密钥 K_confirm = SHA256(shared || 0x01) ──
//   与 device 端 cukex_derive_confirm_key 严格对称 (同 label 0x01)。
//   shared_len 一般 = PRIME_BYTES。用一次性 SHA256 (与本文件其它调用一致,
//   避免 OpenSSL 3.0 对 SHA256_Init/Update/Final 的弃用告警)。
void host_derive_confirm_key(const uint8_t* shared_le, uint32_t shared_len,
                             uint8_t        out_kc[SHA256_OUTPUT_LEN_BYTES])
{
    // shared (<=PRIME_BYTES) + 1 字节 label
    uint8_t buf[PRIME_BYTES + 1];
    memcpy(buf, shared_le, shared_len);
    buf[shared_len] = 0x01;
    SHA256(buf, shared_len + 1, out_kc);
    OPENSSL_cleanse(buf, shared_len + 1);
}
