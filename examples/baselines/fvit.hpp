#pragma once
#include "cpu.hpp"
#include <stdexcept>
#include <string>
#include "../../hardware/fpga/sw/encoder_app/src/reference_data.h"
namespace baseline {
struct Fvit {
    struct Block { const int16_t *ln1w,*ln1b,*qkvw,*qkvb,*projw,*projb,*ln2w,*ln2b,*ff1w,*ff1b,*ff2w,*ff2b,*expected; };
    #define B(N) {REF_BLOCK##N##_LN1_W[0],REF_BLOCK##N##_LN1_B[0],REF_BLOCK##N##_QKV_W[0],REF_BLOCK##N##_QKV_B[0],REF_BLOCK##N##_PROJ_W[0],REF_BLOCK##N##_PROJ_B[0],REF_BLOCK##N##_LN2_W[0],REF_BLOCK##N##_LN2_B[0],REF_BLOCK##N##_FF1_W[0],REF_BLOCK##N##_FF1_B[0],REF_BLOCK##N##_FF2_W[0],REF_BLOCK##N##_FF2_B[0],REF_BLOCK##N##_OUTPUT_T2[0]}
    const Block blocks[6]={B(0),B(1),B(2),B(3),B(4),B(5)};
    #undef B
    int threads;
    std::array<int16_t,2560> latent{},norm{},attention{},projected{};
    std::array<int16_t,40*192> qkv{};
    std::array<int16_t,40*128> ff{};
    std::array<int,33> exp_lut{};
    explicit Fvit(int t):threads(t) {for(int i=0;i<33;++i)exp_lut[i]=std::round(std::exp(double(i-32)/8)*64);}
    static int clip(int v) {return std::clamp(v,-128,127);}
    static int round(int v,int scale=64) {return v<0?-((-v+scale/2)/scale):(v+scale/2)/scale;}
    void linear(const int16_t *x,int in,int out,const int16_t *w,const int16_t *b,int16_t *y) {
        #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
        for(int t=0;t<40;++t)for(int o=0;o<out;++o) {
            int sum=64*b[o];
            #pragma omp simd reduction(+:sum)
            for(int k=0;k<in;++k)sum+=x[t*in+k]*w[o*in+k];
            // Type-2 SCALE_CLIP: add half then arithmetic floor shift.
            sum+=32; y[t*out+o]=clip(sum>=0?sum/64:-((-sum+63)/64));
        }
    }
    void ln(const int16_t *w,const int16_t *b) {
        #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
        for(int t=0;t<40;++t) {
            int sum=0;for(int c=0;c<64;++c)sum+=latent[t*64+c];
            int mean=round(sum),var=0;
            for(int c=0;c<64;++c) {int d=latent[t*64+c]-mean;var+=(d*d+2048)/4096;}
            int stdq=std::max(1,int(std::round(std::sqrt(std::max(1,var)*64.0))));
            int inv=std::round(4096.0/stdq);
            for(int c=0;c<64;++c)norm[t*64+c]=clip(round(round((latent[t*64+c]-mean)*inv)*w[c])+b[c]);
        }
    }
    void attend() {
        #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
        for(int h=0;h<8;++h)for(int i=0;i<40;++i) {
            int scores[40],p[40],mx=-128,den=0;
            for(int j=0;j<40;++j) {
                int sum=0;for(int d=0;d<8;++d)sum+=round(qkv[i*192+h*8+d]*qkv[j*192+64+h*8+d]);
                scores[j]=clip(round(sum*3));mx=std::max(mx,scores[j]);
            }
            for(int j=0;j<40;++j) {p[j]=exp_lut[std::max(-32,scores[j]-mx)+32];den+=p[j];}
            for(int j=0;j<40;++j)p[j]=(p[j]*64+den/2)/den;
            for(int d=0;d<8;++d) {
                int sum=0;for(int j=0;j<40;++j)sum+=round(p[j]*qkv[j*192+128+h*8+d]);
                attention[i*64+h*8+d]=clip(sum);
            }
        }
    }
    void encode(const int8_t *tokens,bool verify=false) {
        std::copy_n(tokens,2560,latent.begin());
        for(int bi=0;bi<6;++bi) {
            const auto &b=blocks[bi];ln(b.ln1w,b.ln1b);
            linear(norm.data(),64,192,b.qkvw,b.qkvb,qkv.data());attend();
            linear(attention.data(),64,64,b.projw,b.projb,projected.data());
            for(int i=0;i<2560;++i)latent[i]=clip(latent[i]+projected[i]);
            ln(b.ln2w,b.ln2b);linear(norm.data(),64,128,b.ff1w,b.ff1b,ff.data());
            for(auto &v:ff)v=clip(round(v*(v+128),256));
            linear(ff.data(),128,64,b.ff2w,b.ff2b,projected.data());
            for(int i=0;i<2560;++i) {
                latent[i]=clip(latent[i]+projected[i]);
                if(verify && latent[i]!=b.expected[i])throw std::runtime_error("fViT block "+std::to_string(bi)+" mismatch index="+std::to_string(i)+" got="+std::to_string(latent[i])+" expected="+std::to_string(b.expected[i]));
            }
        }
    }
};
}
