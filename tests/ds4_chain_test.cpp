// Real part protocol, two TCP links, synthetic device arrays. No GPU or weights needed.
#include "../src/ds4/ds4_chain.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

#define CHECK(e) do { if (!(e)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #e); std::abort(); } } while (0)
#define CK(e) CHECK((e) == 0)
namespace maya::ds4 {
using cudaStream_t = int;
using cudaEvent_t = void*;
constexpr int cudaSuccess = 0, cudaEventDisableTiming = 0, cudaHostRegisterPortable = 0;
constexpr int cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, kWin = 16;
int cudaEventCreateWithFlags(void** p, int) { *p = p; return 0; }
int cudaMemcpyAsync(void* a, const void* b, size_t n, int, int) { std::memcpy(a, b, n); return 0; }
int cudaEventSynchronize(void*) { return 0; }
int cudaEventRecord(void*, int) { return 0; }
int cudaStreamSynchronize(int) { return 0; }
void cudaDeviceSynchronize() {}
void cudaSetDevice(int) {}
void cudaGetLastError() {}
void cudaHostUnregister(void*) { std::abort(); }
int cudaHostRegister(void*, size_t, int) { std::abort(); }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Stage {
    struct Stats { int tokens=0, drafts_rounds=0, drafts_offered=0, drafts_accepted=0, draft_reached[8]{}, draft_kept[8]{};
        double layer_ms=0, head_ms=0, draft_ms=0, verify_ms=0; } st;
    struct {
        int dim=5120, nl=40, vocab=129280, n_mtp=0, hc=4, n_exp=384, k_exp=6;
        int d_block=5, d_noise=128799, d_rank=256, d_n_exp=128, d_k=3, win=128;
        std::vector<int> d_targets={37,38,39};
    } g;
    struct { int max_context=256; } o;
    struct Dev { int id=0, st=0; } devs[1];
    struct Layer { int dev=0, src=-1, ik_src=-1; } L[40];
    struct Src { int layer, ratio; uint8_t* ckv[1]; uint8_t* ik[1]; int cap=256; };
    std::vector<Src> srcs;
    struct Xfer { int n; size_t bytes[4]; uint8_t* src[4]; uint8_t* dst[4]; };
    struct FeedPlan { int64_t at=0; int n=0, logits_rows=0, slot=0, skip=0, cut_k=0, cut_r=0;
        std::vector<int> ends, cone; };
    struct Chunk {} c;
    struct Run { std::vector<int> T; std::vector<int64_t> p0;
        bool runs(int,int) const { return true; } int r0(int,int) const { return 0; } };
    size_t topk_stride() const { return 512; }
    size_t cand_stride() const { return 2048; }
    size_t ckv_rb() const { return 288; }
    size_t ik_rb() const { return 80; }
    int chunk=4, chunk_min=1, max_drafts=0, fed_n=0, dq_top_k=0, pen_n=0;
    int64_t pos=0, saved=0;
    uint64_t dq_seed=0, dq_counter=0;
    float dq_temp=0, dq_top_p=0, dq_min_p=0, pen_repeat=0, pen_freq=0, pen_present=0;
    bool drafts_q=false, spec_win=false, halted=false;
    const char* kHalted="halt";
    std::vector<int> toks;
    std::vector<uint8_t> rows, kv, index;
    std::vector<std::unique_ptr<uint8_t[]>> pinned;
    bool halloc(uint8_t*& p, size_t n, std::string&) {
        pinned.emplace_back(new uint8_t[n]); p = pinned.back().get(); return true;
    }
    Xfer hand_xfer(void*, Dev&, int n, bool) {
        Xfer x{4, {n*part_h_row(), (size_t)n*32, n*topk_stride()*4, n*cand_stride()*4}, {}, {}};
        auto p=rows.data();
        for (int i=0;i<4;++i) { x.src[i]=x.dst[i]=p; p+=x.bytes[i]; }
        CHECK(p==rows.data()+n*part_hand_row());
        return x;
    }
    Xfer chunk_xfer(void*, Chunk&, int n, bool b) { return hand_xfer(nullptr, devs[0], n, b); }
    void rollback(int64_t at, int n, int keep) {
        CHECK(pos==at+n && keep>0 && keep<=n);
        pos=at+keep;
    }
    // Three distinct synthetic tail windows. A proposal must never change
    // these; only committed rows, a checkpoint restore or a prefix take may.
    using Rings=std::array<std::array<uint8_t,128>,3>;
    Rings rings{}, saved_rings{};
    bool stale_seed=false;
    void seed_rings() {
        if (!chain.draft_prefix() || !chain.draft_owner()) return;
        for (int i=0;i<3;++i) rings[i].fill((uint8_t)(pos+17+i));
        part_mtp_pos=pos;
    }
    void enable_v9() {
        std::string err;
        CHECK(chain.configure_prefix("1",false,false,err,"1") && chain.version()==9);
        o.max_context=4096;
        saved=-1;
    }
    int calls=0, fail_draft=-1;
    std::vector<int64_t> seeded;
    bool draft(int y, std::vector<int>& d, std::vector<float>& c, std::string& err, float t, float tp, int tk,
               float mp, uint64_t seed, uint64_t counter, int max_n, float floor, float cum, int min_n) {
        if (part_link()) return part_draft(y,d,c,err,t,tp,tk,mp,seed,counter,max_n,floor,cum,min_n);
        CHECK(chain.draft_owner() && g.n_mtp==3 && y>=0 && y<g.vocab && seed==45);
        if (chain.draft_prefix()) {
            CHECK(part_mtp_ready());
            for (int i=0;i<3;++i) for (auto x : rings[i]) CHECK(x==(uint8_t)(pos+17+i));
        }
        if (calls==fail_draft) { err="synthetic DSpark failure"; return false; }
        d={80,81,82,83,84}; c={1,.9f,.8f,.7f,.6f};
        const int keep[]={0,1,5,2,3};
        const int n=keep[calls++%5];
        if (n<5) d[n]=55;
        return true;
    }
    bool verify(int y, const std::vector<int>& draft_ids, float t, float tp, int tk, float mp,
                uint64_t seed, uint64_t counter, int& acc, int& next, std::string& err) {
        if (part_link()) return part_verify(y,draft_ids,t,tp,tk,mp,seed,counter,acc,next,err);
        CHECK(chain.stage==3 && chain.verifies() && (chain.dspark || y==77) && counter==21 && seed==45);
        const int64_t at=pos;
        const int n=(int)draft_ids.size()+1;
        compute(n,part_cur); pos+=n;
        acc=0;
        while (acc<n-1 && draft_ids[acc]==80+acc) ++acc;
        next=80+acc;
        rollback(at,n,acc+1);
        if (chain.dspark) seeded.push_back(pos);
        seed_rings();
        return true;
    }
    bool feed_windows(const int*, int, int, std::string&) { std::abort(); }
    bool forward_chunks(int*, int, int, std::string&) { std::abort(); }
    void reset() {
        pos=0; toks.clear(); part_clear_draft();
        if (chain.draft_prefix()) { rings={}; part_mtp_pos=0; saved=-1; }
        if (part_link()) part_mirror(part::kReset, {});
    }
    void checkpoint(int slot) {
        CHECK(part_mtp_ready());
        saved=pos; saved_rings=rings;
        part::Writer w; w.put<int32_t>(slot); part_mirror(part::kCheckpoint,w);
    }
    bool restore(int64_t limit) {
        part_clear_draft(); if (saved<0 || saved>limit) return false;
        pos=saved; rings=saved_rings; part_mtp_pos=pos; return true;
    }
    int pins=0, marks=0, begins=0, biases=0;
    bool fail_sample=false;
    void pin() { ++pins; }
    void mark(bool b) { ++marks; part::Writer w; w.put<uint8_t>(b); part_mirror(part::kMark,w); }
    // Seed a synthetic 1024-token prefill on kBegin instead of sending 90 MiB
    // of mock activations. The two TCP links, transaction and dispatch are real.
    bool oversized=false, wrong_id=false, fail_load=false;
    void begin_request() {
        ++begins;
        if (!chain.prefix) return;
        pos=1024; toks.assign(1024,7);
        if (wrong_id) ++toks[512];
        kv.front()=10+chain.stage;
        index.front()=20+chain.stage;
        seed_rings();
        if (stale_seed) --part_mtp_pos;
    }
    std::vector<int> slot_checks() const {
        return chain.draft_prefix() && saved>=0 ? std::vector<int>{1} : std::vector<int>{};
    }
    size_t ring_bytes() const { return chain.draft_owner() ? sizeof(rings) : 0; }
    size_t slot_bytes(size_t) const { return oversized ? ChainPrefix::max_bytes+1 : 2+toks.size()*4+ring_bytes(); }
    size_t slot_save(std::vector<uint8_t>& out, std::string&, std::vector<int>) {
        CHECK(!oversized && out.empty());
        out.resize(slot_bytes(0));
        out[0]=kv.front(); out[1]=index.front();
        std::memcpy(out.data()+2,toks.data(),toks.size()*4);
        if (ring_bytes()) std::memcpy(out.data()+2+toks.size()*4,&rings,sizeof(rings));
        return out.size();
    }
    bool slot_load(const uint8_t* data, size_t bytes, int64_t n, std::string&, void*) {
        CHECK(bytes==2+(size_t)n*4+ring_bytes());
        kv.front()=data[0]; index.front()=data[1];
        if (fail_load) return false;   // simulate a partially written stage
        pos=n; toks.resize(n);
        std::memcpy(toks.data(),data+2,n*4);
        if (ring_bytes()) std::memcpy(&rings,data+2+n*4,sizeof(rings));
        saved=-1;
        return true;
    }
    void set_logit_bias(const std::vector<std::pair<int,float>>& e) { biases += (int)e.size(); }

#include "../src/ds4/ds4_part_impl.inc"

    Stage(int from, bool outgoing, const char* cuts="15,30", bool spark=false) {
        std::string err;
        CHECK(chain.configure(cuts, g.nl, from, outgoing, spark, 1, false, err, spark ? "1" : nullptr));
        if (chain.draft_owner()) g.n_mtp=3;
        if (spark) CHECK(chain.draft_geometry(g) && chain.version()==6);
        part_lo=from; part_hi=chain.end(g.nl); part_srv=from>0; front_only=outgoing;
        part_timeout_ms=1000; part_host="127.0.0.1";
        const int cap=spark ? 2048 : 256;   // verify windows past the 1024-token shared start
        rows.resize(kWin*part_hand_row()); kv.resize(4*cap*ckv_rb()); index.resize(4*cap*ik_rb());
        for (int i : {2,8,14,20}) {
            const size_t s=srcs.size();
            srcs.push_back({i, i==20 ? 1 : 2, {kv.data()+s*cap*ckv_rb()}, {index.data()+s*cap*ik_rb()}, cap});
            for (int j=i;j<40;++j) L[j].src=L[j].ik_src=(int)s;
        }
    }
    std::thread serve_one() {
        std::string err;
        CHECK(upstream.listen(0,err));
        return std::thread([this] {
            std::string err;
            CHECK(upstream.accept(err));
            reset();
            std::thread reader([this] { part_reader_loop(); });
            part_session();
            reader.join();
            upstream.close();
        });
    }
    bool link(Stage& next) {
        part_port=next.upstream.listen_port(); std::string e;
        CHECK(part_port>0);
        return part_connect(e);
    }
    // The middle stage must send its own result, not relay the incoming activation or KV unchanged.
    void compute(int n, const PartRows* in, bool prefill=false) {
        std::string err;
        if (in) {
            CHECK(part_src_h2d(*in,0,0,err));
            CHECK(part_hand_h2d(*in,hand_xfer(nullptr,devs[0],n,false),n,0,err));
            const int prev=chain.stage-1;
            CHECK(rows[0]==(prefill && chain.lossy() ? 0 : prev));
            CHECK(rows[2]==prev && rows[n*part_h_row()-1]==prev);
            CHECK(rows[n*part_h_row()]==prev && rows[n*part_hand_row()-1]==prev);
            CHECK(in->src.size()==1 && in->src[0].sidx==chain.stage);
            if (in->src[0].ng) CHECK(in->src[0].ckv[0]==chain.stage-1 && in->src[0].ik[0]==chain.stage-1);
        }
        std::fill(rows.begin(),rows.end(),chain.stage);
        std::fill(kv.begin(),kv.end(),chain.stage);
        std::fill(index.begin(),index.end(),chain.stage);
    }
    std::vector<int64_t> image_rows;
    bool pictures = false;
    bool in_image(int64_t p) const {
        return part_srv ? part_image_row(p) : pictures && p >= 3 && p <= 9;
    }
    void record(const int* t, int n) {
        for (int i = 0; i < n; ++i) {
            CHECK(t[i] >= 0 && t[i] < g.vocab);
            if (in_image(pos+i)) {
                CHECK(t[i] == chain.image_token);
                image_rows.push_back(pos+i);
            }
        }
    }
    bool forward(const int* t, int n, int lr, std::string& err, int sr, bool prefill=false) {
        record(t,n);
        compute(n,part_cur,prefill);
        if (front_only && !part_window_out(pos,n,t,lr,sr,err,prefill)) return false;
        pos+=n;
        if (sr!=0) seed_rings();
        return true;
    }
    bool forward_chunks(const int* t, int n, int lr, std::string& err, int snap, const FeedPlan* fp,
                        int k0, int k1, int after, const std::vector<std::pair<int64_t,bool>>* inner) {
        CHECK(fp && k0==0 && k1==(int)fp->ends.size());
        record(t,n);
        if (front_only && !part_chunks_begin(*fp,true,k0,k1,t,n,lr,snap,after,inner,chunk,err)) return false;
        Run run;
        for (int k=0;k<k1;++k) {
            const int count=fp->ends[k]-(k ? fp->ends[k-1] : 0);
            run.p0.push_back(pos); run.T.push_back(count);
            if (part_srv && !part_chunk_in(run,k,err)) return false;
            compute(count,part_srv ? prx_hold[k%2].get() : nullptr,true);
            if (front_only) CHECK(part_chunk_out(devs[0],0,c,run,k,0,err));
            pos+=count;
        }
        return !front_only || part_chunks_end(n,true,err);
    }
    int sample(float t, float tp, int tk, float mp, uint64_t seed, uint64_t counter) {
        if (chain.stage==3) return fail_sample ? -1 : (int)pos+100;
        CHECK(part_link());
        return part_sample(t,tp,tk,mp,seed,counter);
    }
};

void startup_barrier() {
    namespace fs = std::filesystem;
    using namespace std::chrono_literals;
    Stage a(0,true), b(15,true), c(30,false);
    std::string err;
    CHECK(a.chain.await_downstream(nullptr,err));
    CHECK(!a.chain.await_downstream("relative",err));
    char dir[] = "/tmp/ds4-chain-test-XXXXXX";
    CHECK(mkdtemp(dir));
    const fs::path root(dir), front = root / "front", relay = root / "relay";
    CHECK(!c.chain.await_downstream(dir,err));
    CHECK(!b.chain.await_downstream(dir,err));
    CHECK(!b.chain.await_downstream(relay.c_str(),err,10ms));
    CHECK(err.find("timed out") != std::string::npos);
    fs::create_symlink(front,relay);
    CHECK(!b.chain.await_downstream(relay.c_str(),err));
    CHECK(fs::remove(relay));

    auto wait = [](const part::Chain& chain, const fs::path& path) {
        std::string err;
        return chain.await_downstream(path.c_str(),err,3s);
    };
    auto f = std::async(std::launch::async, wait, a.chain, front);
    auto r = std::async(std::launch::async, wait, b.chain, relay);
    CHECK(r.wait_for(40ms) == std::future_status::timeout);
    auto tc=c.serve_one();
    CHECK(std::ofstream(relay));
    CHECK(r.get() && b.link(c));
    CHECK(f.wait_for(40ms) == std::future_status::timeout);
    auto tb=b.serve_one();
    CHECK(std::ofstream(front));
    CHECK(f.get() && a.link(b));
    int t=0;
    CHECK(a.forward(&t,1,1,err,0));
    CHECK(a.sample(0,1,1,0,0,0)==101);
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    CHECK(fs::remove_all(root)==3);
}

std::array<int64_t,2> exercise(const char* mode) {
    Stage a(0,true), b(15,true), c(30,false);
    std::string err;
    for (auto s : {&a,&b,&c}) CHECK(s->chain.configure_prefill(mode,err));
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    CHECK(a.part_hand_row()==92192);
    a.part_mirror(part::kBegin,{});
    a.part_mirror(part::kPin,{});
    a.mark(true);
    part::Writer pen; pen.put<int32_t>(42); pen.put<float>(1.1f); pen.put<float>(0); pen.put<float>(0);
    a.part_mirror(part::kPenalties,pen);
    part::Writer bias; bias.put<uint32_t>(1); bias.put<int32_t>(23); bias.put<float>(0.4f);
    a.part_mirror(part::kBias,bias);
    int t[16]={};
    Stage::FeedPlan fp; fp.ends={4,8,12,15}; fp.n=15;
    CHECK(a.forward_chunks(t,15,1,err,0,&fp,0,4,0,nullptr));
    a.checkpoint(1);
    CHECK(a.forward(t,1,1,err,0));
    CHECK(a.sample(0,1,1,0,0,0)==116);
    CHECK(a.part_restore_check(15,a.restore(15),15));
    CHECK(a.sample(0,1,1,0,0,0)==115);
    a.reset(); CHECK(a.forward(t,1,0,err,-1,true)); CHECK(a.forward(t,2,1,err,-1,true));
    CHECK(a.sample(0,1,1,0,0,0)==103);
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    CHECK(c.begins==1 && c.pins==1 && c.marks==1 && c.biases==1 && c.pen_n==42);
    CHECK(c.pos==3 && b.pos==3 && b.part_tx_bytes>18*51232 && a.part_tx_bytes>18*51232);
    return {a.part_tx_bytes,b.part_tx_bytes};
}
void vision(bool lookup) {
    Stage a(0,true), b(15,true), c(30,false);
    std::string err;
    for (Stage* s : {&a,&b,&c}) {
        s->chain.lookup=lookup;
        CHECK(s->chain.set_image_token("129264",s->g.vocab,err));
        CHECK(s->chain.version()==(lookup ? 5u : 4u));
    }
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    a.pictures=true;
    int t[12]; std::fill_n(t,12,129264);   // same token, but only the real pixels carry image routing
    CHECK(a.forward(t,2,0,err,0));
    Stage::FeedPlan fp; fp.at=2; fp.ends={4,6}; fp.n=6;
    CHECK(a.forward_chunks(t,6,0,err,0,&fp,0,2,0,nullptr));
    CHECK(a.forward(t,4,1,err,0));
    CHECK(a.sample(0,1,1,0,0,0)==112);
    a.pictures=false;
    a.reset();
    CHECK(a.forward(t,4,1,err,0));
    CHECK(a.sample(0,1,1,0,0,0)==104);
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    for (Stage* s : {&a,&b,&c}) {
        CHECK(s->image_rows==std::vector<int64_t>({3,4,5,6,7,8,9}));
        CHECK(s->part_image_tags.empty());
    }
}
void suffix(bool prefix, const char* mode=nullptr) {
    Stage a(0,true), b(15,true), c(30,false);
    std::string err;
    for (auto s : {&a,&b,&c}) CHECK(s->chain.configure_prefill(mode,err));
    a.chain.lookup=b.chain.lookup=c.chain.lookup=true;
    a.chain.prefix=b.chain.prefix=c.chain.prefix=prefix;
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    int64_t expected=0;
    for (int keep : {0,1,3,2}) {
        std::vector<int> ids={80,81,82};
        if (keep<3) ids[keep]=55;
        int acc=-1, next=-1;
        CHECK(a.verify(77,ids,0,1,1,0,45,21,acc,next,err));
        expected+=keep+1;
        CHECK(acc==keep && next==80+keep && a.pos==expected);
        CHECK(a.sample(0,1,1,0,0,0)==100+expected);
    }
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    CHECK(b.pos==expected && c.pos==expected);
}
void dspark(bool lookup, const char* mode=nullptr) {
    Stage a(0,true,"15,25",true), b(15,true,"15,25",true), c(25,false,"15,25",true);
    a.chain.lookup=b.chain.lookup=c.chain.lookup=lookup;
    std::string err;
    for (auto s : {&a,&b,&c}) CHECK(s->chain.configure_prefill(mode,err));
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    a.part_mirror(part::kBegin,{});
    int y=77;
    int64_t expected=0;
    std::vector<int> ids;
    std::vector<float> conf;
    auto request=[&] { return a.draft(y,ids,conf,err,0,1,1,0,45,21,5,0,0,0); };
    a.checkpoint(1);
    for (int keep : {0,1,5,2}) {
        CHECK(request());
        CHECK(ids.size()==5 && conf.size()==5 && conf[1]==.9f && !a.drafts_q && a.pos==expected);
        int acc=-1,next=-1;
        CHECK(a.verify(y,ids,0,1,1,0,45,21,acc,next,err));
        expected+=keep+1;
        CHECK(acc==keep && next==80+keep && a.pos==expected && a.part_pre.have);
        y=next;
    }
    CHECK(a.part_pre_hits==3); // three piggybacked replies, no relay-generated drafts
    CHECK(a.draft(y,ids,conf,err,0,1,1,0,45,21,5,.85f,0,0));
    CHECK(ids.size()==2 && conf.size()==2 && a.part_pre_hits==4); // front re-applies tighter cut
    CHECK(a.sample(0,1,1,0,45,21)==112 && a.part_pre.have);
    CHECK(a.part_restore_check(0,a.restore(0),0));
    CHECK(!a.part_pre.have && request() && a.part_pre_hits==4);
    a.reset(); CHECK(a.sample(0,1,1,0,45,21)==100 && !a.part_pre.have);
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    CHECK((c.seeded==std::vector<int64_t>{1,3,9,12}));
    CHECK(c.calls==7 && a.calls==0 && b.calls==0 && b.pos==0 && c.pos==0);
}
void dspark_failure(int fail) {
    Stage a(0,true,"15,25",true), b(15,true,"15,25",true), c(25,false,"15,25",true);
    c.fail_draft=fail;
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    std::vector<int> ids;
    std::vector<float> conf;
    std::string err;
    if (fail<0) ++a.pos; // stale draft request
    bool ok=a.draft(77,ids,conf,err,0,1,1,0,45,21,5,0,0,0);
    if (fail==1) {
        CHECK(ok);
        int acc=-1,next=-1;
        ok=a.verify(77,ids,0,1,1,0,45,21,acc,next,err);
        CHECK(acc==-1);
    }
    CHECK(!ok && a.front_dead && !a.part_pre.have);
    if (fail>=0) CHECK(err.find("synthetic DSpark failure")!=std::string::npos);
    CHECK(!a.part_recover(0,true,err));
    tb.join(); b.pc->close(); tc.join();
}
void dspark_guards() {
    std::string err;
    CHECK(!part::Chain().configure(nullptr,40,0,true,true,1,false,err,"1"));
    CHECK(!part::Chain().configure("15,25",40,0,true,false,1,false,err,"1"));
    CHECK(!part::Chain().configure("15,25",40,0,true,true,1,false,err,"0"));
    Stage a(0,true,"15,25",true);
    CHECK(!a.chain.draft_owner());
    a.g.n_mtp=3; CHECK(!a.chain.draft_geometry(a.g));
    a.g.n_mtp=0; a.g.d_targets[0]=24; CHECK(!a.chain.draft_geometry(a.g));
    std::vector<int> slots;
    for (int i=127;i>=0;--i) slots.push_back(i);
    CHECK(part::Chain::draft_slots(128,128,-1,slots));
    CHECK(!part::Chain::draft_slots(128,128,0,slots));
    slots[2]=slots[1]; CHECK(!part::Chain::draft_slots(128,128,-1,slots));
    slots[2]=-1; CHECK(!part::Chain::draft_slots(128,128,-1,slots));
    for (int bad=0; bad<6; ++bad) {
        part::Writer w;
        w.put<int64_t>(bad==0 ? 99 : 12);
        w.put<int32_t>(bad==1 ? 1000000000 : 1);
        w.put<uint8_t>(bad==2);
        w.put<int32_t>(bad==3 ? a.g.vocab : 89);
        if (bad!=4) w.put<float>(bad==5 ? 1.1f : .9f);
        part::Reader r(w.b); a.part_take_pre(r,77,12);
        CHECK(r.bad && !a.part_pre.have);
    }
    for (int bad=0;bad<3;++bad) {
        Stage b(15,true,"15,25",true), c(25,false,"15,25",bad!=0);
        if (bad==1) c.chain.lookup=true;
        if (bad==2) c.g.n_mtp=0;
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join();
    }
}
enum class Fault { none, bad_id, capacity, partial, stale_seed };
void shared_prefix(bool lookup, Fault fault, bool spark=false) {
    using Use = ChainPrefix::Use;
    Stage a(0,true,"15,30",spark), b(15,true,"15,30",spark), c(30,false,"15,30",spark);
    std::string err;
    for (Stage* s : {&a,&b,&c}) {
        s->o.max_context=4096;
        s->chain.lookup=lookup;
        if (spark) s->enable_v9();
        else CHECK(s->chain.configure_prefix("1",false,false,err) && s->chain.version()==(lookup ? 8u : 7u));
    }
    c.stale_seed=fault==Fault::stale_seed;
    c.wrong_id=fault==Fault::bad_id;
    c.oversized=fault==Fault::capacity;
    b.fail_load=fault==Fault::partial;
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    std::vector<int> ids(1025,7);
    auto& start=a.shared_start;
    CHECK(start.plan(ids,1024,false)==Use::keep);
    CHECK(start.plan(ids,1023,false)==Use::none);
    CHECK(start.plan(ids,1025,false)==Use::none);
    CHECK(start.plan(ids,1024,true)==Use::none);
    a.begin_request(); a.part_mirror(part::kBegin,{});
    int64_t ack=-1;
    const bool kept=a.part_prefix(part::kPrefixKeep,ids.data(),1024,ack);
    if (fault==Fault::bad_id || fault==Fault::stale_seed) {
        CHECK(!kept && a.front_dead && !a.part_link());
    } else if (fault==Fault::capacity) {
        CHECK(kept && ack==0 && a.sample(0,1,1,0,0,0)==1124);
    } else {
        CHECK(kept && ack==1024);
        ids.back()=91;   // a different user turn
        CHECK(start.plan(ids,1024,false)==Use::take);
        CHECK(start.plan(ids,1024,true)==Use::none);
        ids.push_back(0);
        CHECK(start.plan(ids,1025,false)==Use::none);
        ++ids[1023];   // an unrelated request overwrites the active state on all stages
        CHECK(start.plan(ids,1024,false)==Use::none);
        a.reset(); CHECK(a.forward(ids.data(),1,1,err,-1));
        CHECK(a.sample(0,1,1,0,0,0)==101 && a.kv.front()==1);
        --ids[1023];
        CHECK(start.plan(ids,1024,false)==Use::take);
        const bool taken=a.part_prefix(part::kPrefixTake,ids.data(),1024,ack);
        if (fault==Fault::partial) CHECK(!taken && a.front_dead && !a.part_link());
        else CHECK(taken && ack==1024 && a.sample(0,1,1,0,0,0)==1124);
    }
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    if (fault==Fault::partial) CHECK(a.pos==1 && b.pos==1 && c.pos==1024);
    for (Stage* s : {&a,&b,&c}) {
        if (fault==Fault::bad_id || fault==Fault::capacity || fault==Fault::stale_seed)
            CHECK(s->shared_start.ids.empty() && s->shared_start.state.empty());
        if (fault==Fault::none) {
            CHECK(s->pos==1024 && s->toks==std::vector<int>(1024,7));
            CHECK(s->kv.front()==10+s->chain.stage && s->index.front()==20+s->chain.stage);
        }
    }
}
void draft_prefix(bool fail) {
    Stage a(0,true,"15,25",true), b(15,true,"15,25",true), c(25,false,"15,25",true);
    for (Stage* s : {&a,&b,&c}) s->enable_v9();
    if (fail) c.fail_draft=1;   // fail the piggybacked proposal after a successful take
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    std::string err;
    std::vector<int> start(1024,7), ids;
    std::vector<float> conf;
    int64_t ack=0;
    auto take=[&] {
        CHECK(a.part_prefix(part::kPrefixTake,start.data(),1024,ack) && ack==1024);
        CHECK(a.pos==1024 && !a.part_pre.have && a.part_pre.d.empty() && !a.part_dargs.set);
    };
    a.begin_request(); a.part_mirror(part::kBegin,{});
    CHECK(a.part_prefix(part::kPrefixKeep,start.data(),1024,ack) && ack==1024);
    a.reset(); take();
    a.checkpoint(1);
    int y=77, next=-1, acc=-1;
    auto request=[&] { return a.draft(y,ids,conf,err,0,1,1,0,45,21,5,0,0,0); };
    auto verify=[&] { return a.verify(y,ids,0,1,1,0,45,21,acc,next,err); };
    CHECK(request());
    if (fail) {
        CHECK(!verify() && acc==-1 && a.front_dead && !a.part_link() && !a.part_pre.have);
        CHECK(!a.part_recover(1024,true,err));
        tb.join(); b.pc->close(); tc.join();
        return;
    }
    CHECK(verify() && acc==0 && a.pos==1025 && a.part_pre.have);
    y=next;
    CHECK(a.part_restore_check(1024,a.restore(1024),1024));
    CHECK(!a.part_pre.have && request() && verify() && acc==5 && a.pos==1030);
    y=next;
    CHECK(a.part_pre.have && a.part_pre.y==y);
    take();   // same seed, different history: never consume the old proposal
    CHECK(request() && a.part_pre_hits==0 && verify() && acc==3 && a.pos==1028);
    take();
    CHECK(a.sample(0,1,1,0,45,21)==1124 && !a.part_pre.have);
    a.pc->close(); tb.join(); b.pc->close(); tc.join();
    CHECK((c.seeded==std::vector<int64_t>{1025,1030,1028}));
    CHECK(c.calls==6 && a.calls==0 && b.calls==0 && c.part_mtp_ready());
    for (int i=0;i<3;++i) for (auto x : c.rings[i]) CHECK(x==17+i);
    for (Stage* s : {&a,&b,&c}) CHECK(!s->part_dargs.set && s->saved<0 && s->pos==1024);
}
void draft_prefix_guards() {
    std::string err;
    Stage tail(25,false,"15,25",true);
    auto& k=tail.chain;
    CHECK(!k.configure_prefix("1",false,false,err));   // still rejected without v9 opt-in
    CHECK(!k.configure_prefix("0",false,false,err,"1"));
    CHECK(!k.configure_prefix("1",false,false,err,"bad"));
    CHECK(!k.configure_prefix("1",true,false,err,"1"));
    CHECK(!k.configure_prefix("1",false,true,err,"1"));
    k.lookup=true; CHECK(!k.configure_prefix("1",false,false,err,"1")); k.lookup=false;
    CHECK(k.version()==6);
    tail.enable_v9();
    CHECK(!k.set_image_token("129264",tail.g.vocab,err));
    struct Ring { bool mtp=false; uint8_t* win=nullptr; };
    std::vector<Ring> layers(40);
    for (auto& ring : tail.rings) layers.push_back({true,ring.data()});
    CHECK(k.draft_prefix_layout(tail.g,layers,256,128));
    CHECK(!k.draft_prefix_layout(tail.g,layers,256,127));
    CHECK(!k.draft_prefix_layout(tail.g,layers,128,128));
    layers.back().win=nullptr; CHECK(!k.draft_prefix_layout(tail.g,layers,256,128));
    layers.pop_back(); CHECK(!k.draft_prefix_layout(tail.g,layers,256,128));
    std::vector<int> ends={256,512,513};
    k.fit_draft_window(ends,128);
    CHECK((ends==std::vector<int>{256,385,513}));
    Stage relay(15,true,"15,25",true);
    relay.enable_v9();
    part::Writer hello; k.write(hello);
    part::Reader ok(hello.b); CHECK(relay.chain.matches(ok,1));
    hello.b.push_back(0); part::Reader extra(hello.b); CHECK(!relay.chain.matches(extra,1));
    hello.b.resize(16); part::Reader legacy(hello.b); CHECK(!relay.chain.matches(legacy,1));
    for (int version : {6,7,8,9}) {
        Stage b(15,true,"15,25",true), c(25,false,"15,25",version==6 || version==9);
        b.enable_v9();
        if (version==9) { c.enable_v9(); c.g.n_mtp=0; }
        if (version==7 || version==8) {
            CHECK(!c.chain.configure_prefix("1",false,false,err,"1"));
            c.chain.lookup=version==8; CHECK(c.chain.configure_prefix("1",false,false,err));
        }
        CHECK(c.chain.version()==(uint32_t)version);
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join();
    }
}
void prefill_bits() {
    constexpr uint32_t input[]={0,0x80000000,0x00008000,0x00008001,0x007fffff,0x3f807fff,
        0x3f808000,0x3f808001,0x3f818000,0xbf818000,0x7f7fffff,0x7f800000,0xff800000,0x7f800001,0xffffffff};
    constexpr uint16_t output[]={0,0x8000,0,1,0x0080,0x3f80,0x3f80,0x3f81,0x3f82,0xbf82,
        0x7f80,0x7f80,0xff80,0x7fc0,0xffff};
    uint8_t wire[sizeof(input)+1], control[sizeof(input)+1], got[sizeof(input)+1];
    std::memcpy(wire+1,input,sizeof(input)); std::memcpy(control+1,input,sizeof(input));
    CHECK(part::pack_prefill_h(wire+1,std::size(input),true)==5);
    CHECK(part::pack_prefill_h(control+1,std::size(input),false)==5);
    CHECK(!std::memcmp(wire+1,output,sizeof(output)));
    part::unpack_prefill_h(got+1,wire+1,std::size(input));
    CHECK(!std::memcmp(got+1,control+1,sizeof(input)));
    for (uint32_t i=0;i<65536;++i) {
        if ((i&0x7fff)>0x7f80) continue;
        CHECK(part::prefill_bf16(i<<16)==i);
        if ((i&0x7fff)<0x7f80) CHECK(part::prefill_bf16((i<<16)|0x8000)==i+(i&1));
    }
}

// Distinct planes and an unaligned payload. Verify every byte, including rows
// omitted from each plane, and that KV/index rows are not sliced at r0.
void prefill_frame(const char* mode, int r0, bool hand) {
    Stage a(0,true), b(15,true);
    std::string err;
    for (auto s : {&a,&b}) CHECK(s->chain.configure_prefill(mode,err));
    a.part_src_list(a.part_hi);
    constexpr int T=4;
    const int sent=hand ? T-r0 : 0;
    for (auto v : {&a.rows,&a.kv,&a.index})
        for (size_t i=0;i<v->size();++i) (*v)[i]=(uint8_t)(i*73+i/251);
    auto src=a.chunk_xfer(nullptr,a.c,T,true), dst=b.chunk_xfer(nullptr,b.c,T,false);
    for (size_t i=0;i<src.bytes[0];i+=4) {
        uint32_t bits=0x3f800000u+(uint32_t)i+0x8001;
        std::memcpy(src.src[0]+i,&bits,4);
    }
    part::Writer w;
    const size_t raw=a.part_rows_hdr(w,0,T,hand,0,r0);
    const size_t header=w.b.size();
    w.b.resize(header+raw);
    CHECK(a.part_rows_d2h(w.b.data()+header,0,T,hand ? &src : nullptr,0,0,err,r0));
    const auto original=w.b;
    const size_t wire=a.part_pack_prefill(w.b.data()+header,raw,sent);
    w.b.resize(header+wire);
    CHECK(wire==2*(a.ckv_rb()+a.ik_rb())+sent*(a.chain.compressed() ? 51232 : 92192));
    if (!a.chain.lossy() || !hand) CHECK(original==w.b);
    auto parses=[&](const std::vector<uint8_t>& bytes, bool prefill=true) {
        Stage::PartRows pr; part::Reader r(bytes); return b.part_rows_parse(r,pr,prefill);
    };
    w.b.push_back(0); CHECK(!parses(w.b)); w.b.pop_back();
    const auto last=w.b.back(); w.b.pop_back(); CHECK(!parses(w.b)); w.b.push_back(last);
    if (hand && a.chain.compressed()) CHECK(!parses(original) && !parses(w.b,false));
    auto bad=w.b;
    std::memcpy(bad.data()+header-4,&T,4); CHECK(!parses(bad));
    Stage::PartRows pr; part::Reader r(w.b);
    CHECK(b.part_rows_parse(r,pr,true) && r.at==r.n && pr.T==(hand ? T : 0) && pr.r0==r0);
    if (pr.expanded) std::vector<uint8_t>().swap(w.b);   // reader releases the TCP buffer
    CHECK(b.part_src_h2d(pr,0,0,err));
    CHECK(!std::memcmp(a.srcs[2].ckv[0],b.srcs[2].ckv[0],2*a.ckv_rb()));
    CHECK(!std::memcmp(a.srcs[2].ik[0],b.srcs[2].ik[0],2*a.ik_rb()));
    if (!hand) { CHECK(!pr.hand); return; }
    std::fill(b.rows.begin(),b.rows.end(),0xa5);
    CHECK(b.part_hand_h2d(pr,dst,T,0,err));
    for (int i=0;i<4;++i) {
        const size_t skip=src.bytes[i]/T*r0;
        CHECK(std::all_of(dst.dst[i],dst.dst[i]+skip,[](uint8_t x){return x==0xa5;}));
        if (i==0 && a.chain.lossy()) {
            for (size_t j=skip;j<src.bytes[i];j+=4) {
                uint32_t bits=0, actual=0;
                std::memcpy(&bits,src.src[i]+j,4); std::memcpy(&actual,dst.dst[i]+j,4);
                CHECK(actual==((bits+0x8000u)&0xffff0000u));   // odd low bits: never a tie
            }
        } else CHECK(!std::memcmp(src.src[i]+skip,dst.dst[i]+skip,src.bytes[i]-skip));
    }
}

void prefill_guards() {
    std::string err;
    CHECK(!part::Chain().configure_prefill("bf16",err));
    Stage front(0,true);
    CHECK(!front.chain.configure_prefill("auto",err));
    for (auto mode : {"fp32","round","bf16"}) {
        prefill_frame(mode,0,false);
        for (int r0 : {0,1,3}) prefill_frame(mode,r0,true);
        Stage b(15,true), c(30,false);
        CHECK(b.chain.configure_prefill(mode,err));
        CHECK(c.chain.configure_prefill(b.chain.compressed() ? "round" : "bf16",err));
        part::Writer ack; c.chain.write(ack);
        part::Reader mismatch(ack.b); CHECK(!b.chain.matches(mismatch,1));
        ack.b.resize(12); part::Reader legacy(ack.b); CHECK(b.chain.matches(legacy,1)==!b.chain.lossy());
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join(); CHECK(c.pos==0);
    }
    // A compatible downstream link must not permit a legacy front to join.
    Stage b(15,true), c(30,false);
    CHECK(b.chain.configure_prefill("bf16",err) && c.chain.configure_prefill("bf16",err));
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(!front.link(b)); tb.join();
    b.pc->close(); tc.join(); CHECK(c.pos==0);
}

void prefill_disconnect() {
    Stage b(15,true), c(30,false);
    std::string err;
    CHECK(b.chain.configure_prefill("bf16",err) && c.chain.configure_prefill("bf16",err));
    auto tc=c.serve_one(); CHECK(b.link(c));
    Stage::FeedPlan fp; fp.ends={4,7}; fp.n=7;
    int t[7]={};
    CHECK(b.part_chunks_begin(fp,true,0,2,t,7,1,0,0,nullptr,b.chunk,err));
    b.compute(4,nullptr,true);
    Stage::Run run{{4},{0}};
    CHECK(b.part_chunk_out(b.devs[0],0,b.c,run,0,0,err));
    { std::lock_guard<std::mutex> lk(b.ptx.mu); b.ptx.done=true; }
    b.ptx.cv.notify_one(); b.ptx.th.join(); CHECK(!b.ptx.bad);
    b.pc->close();   // no second frame, no end marker: both chunk and outer run must wake
    tc.join(); CHECK(c.pos==4);
}

void failure() {
    Stage a(0,true), b(15,true), c(30,false);
    c.fail_sample=true;
    auto tc=c.serve_one(); CHECK(b.link(c));
    auto tb=b.serve_one(); CHECK(a.link(b));
    int t=0;
    std::string err;
    CHECK(a.forward(&t,1,1,err,0));
    CHECK(a.sample(0,1,1,0,0,0)==-2);
    tb.join(); tc.join();
    CHECK(a.front_dead && b.front_dead && !a.part_link() && !b.part_link());
    CHECK(!a.part_recover(1,true,err));
    CHECK(a.part_hi==15 && b.part_hi==30);
}
} // namespace maya::ds4

int main() {
    using namespace maya::ds4;
    setenv("MAYA_DS4_CHAIN","15,30",1);
    std::string err;
    for (auto s : {"15,15", "30,15", "15,40", "-2,1", "15,30x", "1", "0,2"})
        CHECK(!part::Chain().configure(s,40,0,true,false,1,false,err));
    CHECK(!part::Chain().configure("15,30",40,15,false,false,1,false,err));
    CHECK(!part::Chain().configure("15,30",40,15,true,true,1,false,err));
    CHECK(!part::Chain().configure("15,30",40,15,true,false,2,false,err));
    CHECK(!part::Chain().configure(nullptr,40,15,true,false,1,false,err));
    CHECK(part::Chain().configure(nullptr,40,15,false,true,1,false,err));
    {
        Stage front(0,true,"14,29"), relay(14,true,"14,29"), tail(29,false,"14,29");
        for (int j=0; j<4; ++j) {
            CHECK(front.part_keep_source(j)==(j<2));
            CHECK(relay.part_keep_source(j)==(j>=2));
            CHECK(tail.part_keep_source(j)==(j==3));
        }
        relay.L[35].ik_src=1; // a source read only after both cuts
        CHECK(relay.part_keep_source(1));
    }
    {
        Stage front(0,true,"13,24"), relay(13,true,"13,24"), tail(24,false,"13,24");
        for (int j=0; j<4; ++j) {
            CHECK(front.part_keep_source(j)==(j<2));
            CHECK(relay.part_keep_source(j)==(j>=1)); // layer 13 still reads source 8
            CHECK(tail.part_keep_source(j)==(j==3));
        }
    }
    CHECK(!part::Chain().configure_prefix("1",false,false,err));
    {
        Stage b(15,true), c(30,false);
        CHECK(!b.chain.configure_prefix("1",true,false,err));
        CHECK(!b.chain.configure_prefix("1",false,true,err));
        CHECK(!b.chain.configure_prefix("yes",false,false,err));
        CHECK(b.chain.configure_prefix("1",false,false,err));
        CHECK(c.chain.configure_prefix("0",false,false,err) && c.chain.version()==2);
        part::Writer legacy; c.chain.write(legacy);
        part::Reader short_ack(legacy.b);
        CHECK(!b.chain.matches(short_ack,1));
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join();
    }
    {
        Stage b(15,true), c(30,false);
        b.chain.prefix=c.chain.prefix=true;
        c.chain.lookup=true;   // v7 and v8 must not mix either
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join();
    }
    for (auto fault : {Fault::none,Fault::bad_id,Fault::capacity,Fault::partial}) shared_prefix(false,fault);
    shared_prefix(true,Fault::none);
    draft_prefix_guards();
    for (auto fault : {Fault::none,Fault::bad_id,Fault::capacity,Fault::partial,Fault::stale_seed})
        shared_prefix(false,fault,true);
    draft_prefix(false);
    draft_prefix(true);
    startup_barrier();
    prefill_bits();
    prefill_guards();
    prefill_disconnect();
    const auto baseline=exercise(nullptr), rounded=exercise("round"), compressed=exercise("bf16");
    CHECK(rounded==baseline);
    for (int hop : {0,1}) CHECK(baseline[hop]-compressed[hop]==18*40960);
    suffix(true,"bf16");
    vision(false);
    vision(true);
    for (auto token : {"0", "-1", "129280", "129264x", "123456789123456789123456789"}) {
        Stage a(0,true);
        CHECK(!a.chain.set_image_token(token,a.g.vocab,err));
    }
    for (int id : {-1,129263}) {
        Stage b(15,true), c(30,false);
        b.chain.image_token=129264;
        c.chain.image_token=id;
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join();
    }
    suffix(false);
    suffix(true);
    {
        Stage a(0,true);
        a.chain.dspark=true;
        CHECK(!a.chain.set_image_token("129264",a.g.vocab,err));
        CHECK(!a.chain.vision() && a.chain.version()==6);
        CHECK(!a.chain.configure_prefix("1",false,false,err));
        a.chain.dspark=false;
        CHECK(a.chain.set_image_token("129264",a.g.vocab,err));
        CHECK(!a.chain.configure_prefix("1",false,false,err));
        CHECK(!a.chain.prefix && a.chain.version()==4);
    }
    dspark_guards();
    dspark(false);
    dspark(true);
    dspark(false,"bf16");
    for (int fail : {-1,0,1}) dspark_failure(fail);
    failure();
    {
        Stage b(15,true), c(30,false);
        b.chain.lookup=true;
        auto tc=c.serve_one(); CHECK(!b.link(c)); tc.join();
    }
    Stage bad(15,true,"15,29"), tail(30,false);
    auto worker=tail.serve_one(); CHECK(!bad.link(tail)); worker.join();
    std::puts("ds4_chain_test: OK");
}
