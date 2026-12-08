// tinystt_reference.hpp — host side of the fViT GPU port's model: the host reference encoder (for the check on random
// inputs) and the upload of the weights and the derivation of every shift from the archive's exponents (build()).
//
// Author: Nicholas Fry (cereals-benchmarks commit 1318bf3, jetson/src/tinystt_gpu.cu). Split from that file and
// commented for review; the code is unchanged (README.md "Identity").
//
// Included once, by tinystt_gpu.cu, inside its anonymous namespace, after tinystt_kernels.cuh (the measured file's
// order). Untimed: everything here runs before timing or in the checks.

// ---- host reference (cpu_baseline.cpp's encoder, for the random inputs) ----
// The same integer steps as the kernels, one value at a time in plain loops, on int vectors. Weights are row-major
// [o][k] here, as in the archive. The test vectors cover the archive's 16 crops; this reference covers anything else.
struct HostLin { std::vector<int8_t> w; std::vector<int> b; int in,out; };
struct HostPass { HostLin qkv,proj,ff1,ff2; std::vector<int> g1,b1,g2,b2; PassP s; };
struct HostModel { HostLin embed,latent; std::vector<int8_t> extra; int x0a,x0b,x0s; std::vector<HostPass> p; };
void host_lin(const HostLin &L,const int *x,int n,int *y) {
    for(int t=0;t<n;++t) for(int o=0;o<L.out;++o) {
        int acc=L.b[o];
        for(int k=0;k<L.in;++k) acc+=x[t*L.in+k]*L.w[o*L.in+k];
        y[t*L.out+o]=lane8(acc);
    }
}
void host_encode(const HostModel &M,int n_passes,const int8_t *pic,int8_t *latent) {
    std::vector<int> P(T*NPIC),tok(TD),x0(TD),x(TD),z(TD),qkv(T*QKVN),q(TD),k(TD),v(TD),o(TD),a(TD),hid(T*HID),m(TD),lat(T*LAT),pr(T);
    for(int i=0;i<T*NPIC;++i) P[i]=pic[i];
    host_lin(M.embed,P.data(),T,tok.data());
    for(int i=0;i<TD;++i) x[i]=x0[i]=addrq(tok[i],M.extra[i],M.x0a,M.x0b,M.x0s);
    for(int pi=0;pi<n_passes;++pi) {
        const HostPass &hp=M.p[pi]; const PassP &s=hp.s;
        if(pi>0) for(int i=0;i<TD;++i) x[i]=clip8(x[i]+x0[i]);
        for(int i=0;i<TD;++i) z[i]=clip8(sr(x[i]*hp.g1[i%D]+hp.b1[i%D],s.sh1));
        host_lin(hp.qkv,z.data(),T,qkv.data());
        for(int t=0;t<T;++t) for(int c=0;c<D;++c) {
            q[t*D+c]=clip8(sr(qkv[t*QKVN+c],s.sq)); k[t*D+c]=clip8(sr(qkv[t*QKVN+D+c],s.sk)); v[t*D+c]=clip8(sr(qkv[t*QKVN+2*D+c],s.sv));
        }
        for(int h=0;h<H;++h) for(int ti=0;ti<T;++ti) {
            for(int j=0;j<T;++j) {
                int sum=0;
                for(int d=0;d<HD;++d) sum+=q[ti*D+h*HD+d]*k[j*D+h*HD+d];
                pr[j]=clip8(sr(std::max(clip8(sr(sum,s.ssh)),0),s.psh));
            }
            for(int d=0;d<HD;++d) {
                int sum=0;
                for(int j=0;j<T;++j) sum+=pr[j]*v[j*D+h*HD+d];
                o[ti*D+h*HD+d]=clip8(sr(sum,s.osh));
            }
        }
        host_lin(hp.proj,o.data(),T,a.data());
        for(int i=0;i<TD;++i) x[i]=addrq(x[i],a[i],s.a1a,s.a1b,s.a1s);
        for(int i=0;i<TD;++i) z[i]=clip8(sr(x[i]*hp.g2[i%D]+hp.b2[i%D],s.sh2));
        host_lin(hp.ff1,z.data(),T,hid.data());
        for(auto &h:hid) h=clip8(sr(std::max(h,0),s.hsh));
        host_lin(hp.ff2,hid.data(),T,m.data());
        for(int i=0;i<TD;++i) x[i]=addrq(x[i],m[i],s.a2a,s.a2b,s.a2s);
    }
    host_lin(M.latent,x.data(),T,lat.data());
    for(int i=0;i<T*LAT;++i) latent[i]=int8_t(lat[i]);
}

// ---- weights to the GPU ----
// One layer from the archive: NAME.w (int8 [out][in]) and NAME.bw (int8 bias, applied as 64 bw).
HostLin host_lin_of(const std::string &n,int out,int in) {
    HostLin L; L.in=in; L.out=out;
    const int8_t *w=TT(n+".w").i8(), *bw=TT(n+".bw").i8();
    L.w.assign(w,w+out*in);
    for(int o=0;o<L.out;++o) L.b.push_back(64*bw[o]);
    return L;
}
// The layer in the three layouts the product modes read (Lin): w8 int8 [k][o], wf float [k][o], w4 int32 [k/4][o]
// with weights k = 4 g .. 4 g + 3 of output o in bytes 0..3 (low byte first, as __dp4a pairs them with x).
Lin upload_lin(const HostLin &L) {
    std::vector<int8_t> w8(size_t(L.in)*L.out); std::vector<float> wf(w8.size()); std::vector<int> w4(size_t(L.in/4)*L.out);
    for(int o=0;o<L.out;++o) for(int k=0;k<L.in;++k) { w8[size_t(k)*L.out+o]=L.w[o*L.in+k]; wf[size_t(k)*L.out+o]=L.w[o*L.in+k]; }
    for(int o=0;o<L.out;++o) for(int g=0;g<L.in/4;++g) {
        uint32_t word=0;
        for(int j=0;j<4;++j) word|=uint32_t(uint8_t(L.w[o*L.in+4*g+j]))<<(8*j);
        w4[size_t(g)*L.out+o]=int(word);
    }
    // FP32 exactness: |x| <= 128 and |w| <= 128, so a partial sum stays below in * 2^14 < 2^24 for in <= 144.
    if(L.in*128*128>=(1<<24)) throw std::runtime_error("FP32 exactness bound exceeded");
    return {gpu::upload(w8),gpu::upload(wf),gpu::upload(w4),gpu::upload(L.b)};
}
std::vector<int> ints(const int8_t *p,int n) { return std::vector<int>(p,p+n); }
std::vector<int> ints(const int32_t *p,int n) { return std::vector<int>(p,p+n); }

// The host model hm and the device model dm for n_passes passes. Pass i uses block B's weights if the archive's
// pass<i>.block is set, else block A's (each block's weights are uploaded once and shared); every pass has its own
// norms and shifts. The shifts are differences of the archive's power-of-two exponents (e.*): e.g. the q rescale
// sq = e_q - e_qkv; the residual adds align the stream and the branch at the smaller exponent (a*a, a*b) and return
// to the stream's (a*s). Every shift must lie in 0..16.
void build(int n_passes,HostModel &hm,Model &dm) {
    const int e_stream=S("e.stream"), e_extra=S("e.extra"), e_embed=S("e.embed_out");
    hm.embed=host_lin_of("embed",D,NPIC); hm.latent=host_lin_of("latent",LAT,D);
    hm.extra.assign(TT("extra").i8(),TT("extra").i8()+TD);
    const int mm=std::min(e_embed,e_extra);
    hm.x0a=e_embed-mm; hm.x0b=e_extra-mm; hm.x0s=e_stream-mm;
    if(n_passes<1 || n_passes>S("n_passes") || n_passes>MAXP) throw std::runtime_error("bad pass count");
    std::map<std::string,Lin> up;
    auto lin=[&](const std::string &n,const HostLin &L){ if(!up.count(n)) up[n]=upload_lin(L); return up[n]; };
    dm.embed=lin("embed",hm.embed); dm.latent=lin("latent",hm.latent);
    dm.extra=gpu::upload(hm.extra); dm.x0a=hm.x0a; dm.x0b=hm.x0b; dm.x0s=hm.x0s; dm.n=n_passes;
    for(int i=0;i<n_passes;++i) {
        const std::string pn="pass"+std::to_string(i+1)+".", wn=S(pn+"block") ? "B." : "A.";
        HostPass hp;
        hp.qkv=host_lin_of(wn+"qkv",QKVN,D); hp.proj=host_lin_of(wn+"proj",D,D);
        hp.ff1=host_lin_of(wn+"ff1",HID,D); hp.ff2=host_lin_of(wn+"ff2",D,HID);
        hp.g1=ints(TT(pn+"norm1.g").i8(),D); hp.b1=ints(TT(pn+"norm1.b").i32(),D);
        hp.g2=ints(TT(pn+"norm2.g").i8(),D); hp.b2=ints(TT(pn+"norm2.b").i32(),D);
        PassP &s=hp.s;
        s.sh1=S(pn+"norm1.shift"); s.sh2=S(pn+"norm2.shift");
        const int e_qkv=S(pn+"e_qkv"), e_q=S(pn+"e_q"), e_k=S(pn+"e_k"), e_v=S(pn+"e_v"), e_s=S(pn+"e_s"), e_p=S(pn+"e_p");
        const int e_ao=S(pn+"e_ao"), e_attn=S(pn+"e_attn_out"), e_ff1=S(pn+"e_ff1"), e_hid=S(pn+"e_hid"), e_mlp=S(pn+"e_mlp_out");
        s.sq=e_q-e_qkv; s.sk=e_k-e_qkv; s.sv=e_v-e_qkv;
        s.ssh=e_s-e_q-e_k; s.psh=e_p-(e_s-6); s.osh=e_ao-e_p-e_v;
        int m=std::min(e_stream,e_attn); s.a1a=e_stream-m; s.a1b=e_attn-m; s.a1s=e_stream-m;
        s.hsh=e_hid-e_ff1;
        m=std::min(e_stream,e_mlp); s.a2a=e_stream-m; s.a2b=e_mlp-m; s.a2s=e_stream-m;
        for(int v:{s.sq,s.sk,s.sv,s.ssh,s.psh,s.osh,s.hsh,s.sh1,s.sh2,s.a1s,s.a2s}) if(v<0 || v>16) throw std::runtime_error("unexpected shift");
        s.qkv=lin(wn+"qkv",hp.qkv); s.proj=lin(wn+"proj",hp.proj); s.ff1=lin(wn+"ff1",hp.ff1); s.ff2=lin(wn+"ff2",hp.ff2);
        s.g1=gpu::upload(hp.g1); s.b1=gpu::upload(hp.b1); s.g2=gpu::upload(hp.g2); s.b2=gpu::upload(hp.b2);
        dm.p[i]=s; hm.p.push_back(hp);
    }
}
