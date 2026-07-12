/*
 * SOURCE: https://github.com/mochimodev/cuda-hashing-algos
 * Authors: Matt Zweil & The Mochimo Core Contributor Team
 * 
 * sha256.cuh CUDA Implementation of SHA256 Hashing    
 *
 * Date: 12 June 2019
 * Revision: 1
 * 
 * Based on the public domain Reference Implementation in C, by
 * Brad Conte, original code here:
 *
 * https://github.com/B-Con/crypto-algorithms
 *
 * This file is released into the Public Domain.
 */

#pragma once

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#ifndef HMAC_BLOCK_SIZE
#define HMAC_BLOCK_SIZE 64               // SHA256 block size,HMAC-SHA256 需要
#endif
#ifndef SHA256_OUTPUT_LEN_BYTES
#define SHA256_OUTPUT_LEN_BYTES 32
#endif
typedef struct {
	unsigned char data[64];
	unsigned int datalen;
	unsigned long long bitlen;
	unsigned int state[8];
} CUDA_SHA256_CTX;
#define SHA256_BLOCK_SIZE 32            // SHA256 outputs a 32 byte digest

void cuda_sha256_hash_batch(unsigned char* in, unsigned int inlen, unsigned char* out, unsigned int n_batch);
__device__ void sha256_hash(unsigned char* in, unsigned int inlen, unsigned char* out);
__device__ void hmac_sha256(
    const unsigned char* key,
    unsigned int key_len,
    const unsigned char* data,
    unsigned int data_len,
    unsigned char* out  // output: 32 bytes
) ;
__device__ void cuda_sha256_init(CUDA_SHA256_CTX *ctx);
__device__ void cuda_sha256_update(CUDA_SHA256_CTX *ctx, const unsigned char data[], size_t len);
__device__ void cuda_sha256_final(CUDA_SHA256_CTX *ctx, unsigned char hash[]);