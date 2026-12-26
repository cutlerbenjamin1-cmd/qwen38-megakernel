// MKEngine::Impl: post-prefill state files (MKEngine::prefill_state), and a conversation's state in the caller's buffers
// (the C API's mk_keep_*).

#include <cerrno>

#include "engine_impl.h"

unsigned long long MKEngine::Impl::file_hash(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    std::vector<uint8_t> b((size_t) 8 << 20);
    unsigned long long h = 0xcbf29ce484222325ULL;
    for (ssize_t r; (r = read(fd, b.data(), b.size())) > 0;) h = wd_hash(b.data(), (size_t) r, h);
    close(fd);
    return h;
}

unsigned long long MKEngine::Impl::self_hash() {
    static unsigned long long h = 0;
    if (h) return h;
#ifdef _WIN32
    char mp[PATH_MAX];
    std::string path = mk_win_module_path(reinterpret_cast<const void *>(&self_hash), mp, sizeof mp) ? mp : "(module)";
#else
    const uintptr_t a = reinterpret_cast<uintptr_t>(&self_hash);
    std::string path = "/proc/self/exe";
    if (FILE * m = fopen("/proc/self/maps", "r")) {
        char line[4096];
        while (fgets(line, sizeof line, m)) {
            unsigned long lo, hi;
            if (sscanf(line, "%lx-%lx", &lo, &hi) != 2 || a < lo || a >= hi) continue;
            const char * p = strchr(line, '/');
            if (p) {
                path = p;
                while (!path.empty() && (path.back() == '\n' || path.back() == ' ')) path.pop_back();
            }
            break;
        }
        fclose(m);
    }
#endif
    h = file_hash(path);
    if (!h) throw std::runtime_error("state files: cannot read " + path + " to identify the build");
    return h;
}

std::string MKEngine::Impl::hex64(unsigned long long v) {
    char b[24];
    snprintf(b, sizeof b, "%016llx", v);
    return b;
}

// an environment entry whose name marks a secret: one of these words between the _ of the name (MK_API_KEY, MK_CLIENT_KEY,
// MK_HF_TOKEN). The engine reads no such variable, and the key is stored in clear text.
static bool secret_name(const char * e) {
    std::string w;
    for (const char * c = e;; c++) {
        if (*c && *c != '=' && *c != '_') {
            w += (char) std::toupper((unsigned char) *c);
            continue;
        }
        for (const char * s : {"KEY", "TOKEN", "SECRET", "PASS", "PASSWORD", "APIKEY", "PASSWD", "PWD", "AUTH", "CREDENTIAL", "CREDENTIALS"})
            if (w == s) return true;
        if (!*c || *c == '=') return false;
        w.clear();
    }
}

// the payload checksum: wd_hash of each region's ST_PIECE-byte pieces (from the region's start; the last one shorter), and
// of those hashes in file order (st_load hashes the pieces on several threads)
static const size_t ST_PIECE = (size_t) 4 << 20;

void MKEngine::Impl::st_name(const std::vector<int> & head, std::string & path, std::string & key) {
    std::ostringstream k;
    k << "mkstate 2 bin " << hex64(self_hash());
    cudaDeviceProp prop; // (a build for several architectures runs on other GPUs too)
    CK(cudaGetDeviceProperties(&prop, cuda_dev));
    k << " gpu " << prop.name << " sm_" << prop.major << prop.minor << " " << prop.multiProcessorCount;
    k << " model " << file_ident(model_path, file);
    k << " mtp " << mtp_desc; // (the MTP block's weights decide its KV slot; none: no slot)
    k << " ctx " << ctx << " kvq8 " << hb.kvq8 << " kvb";
    for (int w = 0; w < 2; w++)
        for (int s = 0; s < N_ATT_SLOTS; s++) k << " " << hb.kvb[w][s] << (w ? hb.kvrv[s] : hb.kvr[s]) << (hb.kvrow[s] ? "w" : "");
    k << " win " << hb.kvwin << " " << hb.kvrc << " rows " << (hb.kvq8 ? hb.kvn : hb.ctx) << " exact " << exact << " cap " << hp.cap << " slots " << N_ATT_SLOTS << " nkv " << NKV
      << " hring " << H_RING << " conv " << CONV_RING;
    // environment: every MK_* setting except those that only change decode, logging, timing or the load path, and no
    // variable whose name marks a secret
    static const char * const skip[] = {"MK_STATE", "MK_POLICY", "MK_PROFILE", "MK_SPEC_LOG", "MK_MEMLOG", "MK_LOADLOG", "MK_LOAD_",
                                        "MK_WDIGEST", "MK_WATCHDOG", "MK_CK_SLOTS", "MK_STACK_LIMIT",
                                        "MK_RESERVE_EARLY", "MK_VRAM_", // (device memory placement / load checks)
                                        "MK_GSB",                     // (gsync bench: decode only)
                                        "MK_COPY_ORACLE",             // (the lookup drafts' source: decode only)
                                        "MK_K1=", "MK_K2=", "MK_K6=", "MK_DATTN=", "MK_PF_GLU_MIX", "MK_K8_NT", "MK_ATTN=",
                                        "MK_ATTN_SPLIT", "MK_ATTN_PV16", "MK_REENC3=", "MK_IQ4NL_Q8=", "MK_AB_F32=", // (former variables: ignored)
                                        "MK_PF_PROFILE", "MK_PF_GAPS", "MK_PF_SYNC", // (prefill timing / launch flow)
                                        "MK_CK_DEVICE", "MK_STORE_", "MK_SLOT_RESERVE", "MK_CUDAMALLOC", // (placement)
                                        "MK_VERBOSE", "MK_AGENTS"}; // (console output)
    std::vector<std::string> env;
    for (char ** e = environ; *e; e++) {
        if (strncmp(*e, "MK_", 3)) continue;
        bool sk = secret_name(*e);
        for (const char * s : skip) sk = sk || !strncmp(*e, s, strlen(s));
        if (!sk) env.push_back(*e);
    }
    std::sort(env.begin(), env.end());
    for (const auto & e : env) k << " env " << e;
    k << " tokens " << head.size() << " " << hex64(wd_hash(reinterpret_cast<const uint8_t *>(head.data()), head.size() * sizeof(int)));
    key = k.str();
    path = st_dir + "/" + hex64(wd_hash(reinterpret_cast<const uint8_t *>(key.data()), key.size())) + ".mks";
}

std::vector<std::pair<char *, size_t>> MKEngine::Impl::st_regions(int hend) {
    std::vector<std::pair<char *, size_t>> r;
    const size_t cx = (size_t) (hb.kvq8 ? hb.kvn : hb.ctx), n = std::min(cx, (size_t) hend); // (row stride per kv head)
    for (int s = 0; s < kv_slots; s++)
        for (int w = 0; w < 2; w++)
            for (int g = 0; g < NKV; g++) {
                if (hb.kvq8) {
                    const size_t rb = (size_t) HD * hb.kvb[w][s] / 8;
                    r.push_back({reinterpret_cast<char *>(hb.kvp[w][s]) + (size_t) g * cx * rb, n * rb});
                    r.push_back({reinterpret_cast<char *>(hb.kvs[w][s] + (size_t) g * cx * (HD / 32)), n * (HD / 32) * sizeof(__half)});
                } else {
                    __half * b = static_cast<__half *>(w ? hb.vc : hb.kc) + ((size_t) s * NKV + g) * cx * HD;
                    r.push_back({reinterpret_cast<char *>(b), n * HD * sizeof(__half)});
                }
            }
    for (int s = 0; s < kv_slots; s++)
        for (int w = 0; w < 2; w++)
            if (hb.kvrp[w][s]) {
                r.push_back({reinterpret_cast<char *>(hb.kvrp[w][s]), (size_t) NKV * hb.kvrc * HD});
                r.push_back({reinterpret_cast<char *>(hb.kvrs[w][s]), (size_t) NKV * hb.kvrc * (HD / 32) * sizeof(__half)});
            }
    r.push_back({reinterpret_cast<char *>(hb.dstate), CK_NS * 4});
    r.push_back({reinterpret_cast<char *>(hb.conv), CK_NC * 4});
    r.push_back({reinterpret_cast<char *>(hb.h_hist), CK_NH * 4});
    return r;
}

void MKEngine::Impl::st_save(const std::string & path, const std::string & key, int hend) {
    static const char magic[9] = "MKSTATE2";
    const auto t0 = lclk::now();
    wait_all("the prefill before a state file's save", wd_long());
    mkdir(st_dir.c_str(), 0700); // (a file holds the prompt's state: the owner's alone)
    const auto R = st_regions(hend);
    const std::string tmp = path + ".tmp" + std::to_string(getpid());
    unlink(tmp.c_str()); // (a file or link of that name left by a crash is replaced, not written through)
#ifdef _WIN32
    FILE * f = fopen(tmp.c_str(), "wb");
#else
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    FILE * f = fd >= 0 ? fdopen(fd, "wb") : nullptr;
    if (!f && fd >= 0) close(fd);
#endif
    if (!f) {
        fprintf(stderr, "[mk] state file: cannot write %s (not saved)\n", tmp.c_str());
        return;
    }
    bool ok = fwrite(magic, 8, 1, f) == 1;
    auto w64 = [&](uint64_t v) { ok = ok && fwrite(&v, 8, 1, f) == 1; };
    w64(key.size());
    ok = ok && fwrite(key.data(), 1, key.size(), f) == key.size();
    w64((uint64_t) hend);
    w64(R.size());
    size_t tot = 0;
    for (const auto & r : R) w64(r.second), tot += r.second;
    const size_t PC = (size_t) 64 << 20; // (a multiple of ST_PIECE)
    std::unique_ptr<uint8_t[]> buf(new uint8_t[PC]);
    std::vector<unsigned long long> ph; // (the payload checksum's piece hashes)
    try {
        for (const auto & r : R)
            for (size_t o = 0; ok && o < r.second; o += PC) {
                const size_t n = std::min(PC, r.second - o);
                CK(cudaMemcpy(buf.get(), r.first + o, n, cudaMemcpyDeviceToHost));
                for (size_t q = 0; q < n; q += ST_PIECE) ph.push_back(wd_hash(buf.get() + q, std::min(ST_PIECE, n - q)));
                ok = fwrite(buf.get(), 1, n, f) == n;
            }
    } catch (...) { // (a CUDA error: no half-written file is left behind)
        fclose(f);
        unlink(tmp.c_str());
        throw;
    }
    w64(wd_hash(reinterpret_cast<const uint8_t *>(ph.data()), ph.size() * sizeof(unsigned long long)));
    // on the disk before the rename: after a crash the name holds the old file, no file or the whole new one
    ok = ok && fflush(f) == 0;
#ifdef _WIN32
    ok = ok && _commit(_fileno(f)) == 0;
#else
    ok = ok && (fsync(fileno(f)) == 0 || errno == EINVAL); // (EINVAL: a file system that cannot sync; the checksum holds)
#endif
    ok = (fclose(f) == 0) && ok;
#ifdef _WIN32
    if (ok) remove(path.c_str()); // (rename does not replace an existing file on Windows; a crash here loses the old one)
#endif
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        fprintf(stderr, "[mk] state file: writing %s failed (not saved)\n", path.c_str());
        return;
    }
#ifndef _WIN32
    const int dfd = open(st_dir.c_str(), O_RDONLY); // (the rename on the disk too)
    if (dfd >= 0) {
        fsync(dfd);
        close(dfd);
    }
#endif
    st_s = lsec(t0);
    fprintf(stderr, "[mk] state file saved: %s (%.2f GB, %d positions) in %.2f s\n", path.c_str(), tot / 1e9, hend, st_s);
}

bool MKEngine::Impl::st_load(const std::string & path, const std::string & key, int hend) {
    static const char magic[9] = "MKSTATE2";
    // MK_STATE_WARM_MS (default 1000; 0: off): GPU warm-up before the decode (st_warm, at the end), read first (a value it
    // refuses fails the call before the file is read)
    const double wms = mkenv::env_num("MK_STATE_WARM_MS", 1000.0);
    const auto t0 = lclk::now();
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    const size_t fsz = fstat(fd, &st) == 0 ? (size_t) st.st_size : 0; // (fstat failing: a miss, as an empty file)
    void * mp = fsz ? mmap(nullptr, fsz, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (mp == MAP_FAILED) return false;
    struct Unmap { // (also when a copy below throws)
        void * p;
        size_t n;
        ~Unmap() { munmap(p, n); }
    } unmap{mp, fsz};
    const uint8_t * b = static_cast<const uint8_t *>(mp);
    size_t pos = 0;
    auto r64 = [&](uint64_t & v) {
        if (pos + 8 > fsz) return false;
        memcpy(&v, b + pos, 8);
        pos += 8;
        return true;
    };
    const auto R = st_regions(hend);
    uint64_t kn = 0, h = 0, nr = 0, v = 0;
    bool ok = fsz >= 8 && !memcmp(b, magic, 8);
    pos = 8;
    ok = ok && r64(kn) && pos + kn <= fsz && key.size() == kn && !memcmp(b + pos, key.data(), kn);
    pos += kn;
    ok = ok && r64(h) && h == (uint64_t) hend && r64(nr) && nr == R.size();
    size_t tot = 0;
    for (size_t i = 0; ok && i < R.size(); i++) ok = r64(v) && v == R[i].second, tot += R[i].second;
    ok = ok && pos + tot + 8 == fsz; // (the payload, then its checksum)
    if (!ok) {
        fprintf(stderr, "[mk] state file %s does not match (rewriting it)\n", path.c_str());
        return false;
    }
    wait_all("the work before a state file's restore", wd_long()); // (no copy of an earlier sequence still reading the state)
    { // the payload checksum, on several threads (cold, one thread is bound by its page faults), before any byte reaches
      // the device: a file torn or zeroed by a crash is a miss
        std::vector<std::pair<const uint8_t *, size_t>> pc;
        size_t o = pos;
        for (const auto & r : R) {
            for (size_t q = 0; q < r.second; q += ST_PIECE) pc.push_back({b + o + q, std::min(ST_PIECE, r.second - q)});
            o += r.second;
        }
        std::vector<unsigned long long> ph(pc.size());
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t i; (i = next++) < pc.size();) ph[i] = wd_hash(pc[i].first, pc[i].second);
        };
        std::vector<std::thread> th;
        try {
            for (int t = 0; t < 8; t++) th.emplace_back(work);
        } catch (...) { // (a thread that does not start: the others and this one hash its pieces)
        }
        work();
        for (auto & t : th) t.join();
        uint64_t sum = 0;
        memcpy(&sum, b + o, 8);
        if (wd_hash(reinterpret_cast<const uint8_t *>(ph.data()), ph.size() * sizeof(unsigned long long)) != sum) {
            fprintf(stderr, "[mk] state file %s is damaged: its checksum does not match (rewriting it)\n", path.c_str());
            return false;
        }
    }
    sw_need(hend, true); // (side request: R holds every window ring slot)
    kv_note(0, hend);    // (park copies)
    for (const auto & r : R) {
        CK(cudaMemcpy(r.first, b + pos, r.second, cudaMemcpyHostToDevice));
        pos += r.second;
    }
    kv_top = std::max(kv_top, hend); // (as pf_run of 0 .. hend - 1)
    if (wms > 0) {
        mkl::st_warm(nsm * 4, (unsigned long long) (std::min(wms, 1e12) * 1e6)); // (ns; 1e12 ms: in range, never reached)
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    }
    st_s = lsec(t0);
    fprintf(stderr, "[mk] state file restored: %s (%.2f GB, %d positions) in %.2f s (incl. %.1f s GPU warm-up, MK_STATE_WARM_MS)\n",
            path.c_str(), tot / 1e9, hend, st_s, wms / 1000.0);
    return true;
}

std::string MKEngine::Impl::file_ident(const std::string & p, const gguf::File & f) {
    char rp[PATH_MAX];
    if (!realpath(p.c_str(), rp)) snprintf(rp, sizeof rp, "%s", p.c_str());
    struct stat st{};
    stat(rp, &st);
    const size_t edge = std::min<size_t>(f.size, (size_t) 4 << 20);
    unsigned long long mh = wd_hash(f.base, edge);
    mh = wd_hash(f.base + f.size - edge, edge, mh);
    std::ostringstream k;
#ifdef _WIN32
    k << rp << " " << (long long) st.st_size << " " << (long long) st.st_mtime << ".0";
#else
    k << rp << " " << (long long) st.st_size << " " << (long long) st.st_mtim.tv_sec << "." << (long long) st.st_mtim.tv_nsec;
#endif
    k << " " << hex64(mh);
    return k.str();
}

// ---- a conversation's state in the caller's buffers; Impl "keep" ----
std::string MKEngine::Impl::keep_desc(MKEngine & e) {
    const Impl & I = *e.p_;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, I.cuda_dev));
    std::ostringstream k;
    k << "gpu " << prop.name << " sm_" << prop.major << prop.minor << " " << prop.multiProcessorCount << " kvq8 " << I.hb.kvq8 << " kvb";
    for (int w = 0; w < 2; w++)
        for (int s = 0; s < N_ATT_SLOTS; s++) k << " " << I.hb.kvb[w][s] << (w ? I.hb.kvrv[s] : I.hb.kvr[s]) << (I.hb.kvrow[s] ? "w" : "");
    k << " win " << I.hb.kvwin << " " << I.hb.kvrc << " exact " << I.exact << " slots " << I.kv_slots << " nkv " << NKV << " hring "
      << H_RING << " conv " << CONV_RING << " row " << I.kv_token_bytes() << " ck " << I.ck_block_bytes() << " " << I.ring_bytes_ck;
    return k.str();
}

auto MKEngine::Impl::keep_entry(int id) -> Parked * {
    if (sw_on) throw std::runtime_error("keep: a side request is running");
    if (id == 0) return nullptr;
    const auto it = parked.find(id);
    if (it == parked.end()) throw std::runtime_error("no parked conversation " + std::to_string(id));
    return &it->second;
}

char * MKEngine::Impl::keep_stage(size_t n) {
    if (keep_buf.n >= n) return keep_buf.p;
    mk_host_free(keep_buf.p);
    keep_buf.n = 0;
    if (mk_host_alloc(reinterpret_cast<void **>(&keep_buf.p), n, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return keep_buf.p = nullptr;
    }
    keep_buf.n = n;
    return keep_buf.p;
}

int MKEngine::Impl::keep_rows(MKEngine & e, int id, int a, int b, char * buf, int cap) {
    Impl & I = *e.p_;
    I.own_live();
    Parked * const pk = I.keep_entry(id);
    const int top = pk ? pk->top : I.seq_top();
    if (a < 0 || b <= a || b > top)
        throw std::runtime_error("keep: rows " + std::to_string(a) + " .. " + std::to_string(b) + " of " + std::to_string(top));
    const size_t n = I.kv_token_bytes() * (size_t) (b - a);
    if (!buf || cap < 0 || n > (size_t) cap) throw std::runtime_error("keep: the rows take " + std::to_string(n) + " bytes");
    const bool part = I.hb.kvq8 && b > I.hb.kvn; // (rows the main buffers do not hold: zeros, which keep_put_rows knows)
    if (part) memset(buf, 0, n);
    if (pk) {
        for (const KvRange & r : pk->kv) {
            const int x = std::max(a, r.a), y = std::min(b, r.b);
            if (x >= y) continue;
            const auto from = I.kv_pieces({r}, x, y), to = I.kv_pieces({{a, b, 0}}, x, y);
            for (size_t k = 0; k < to.size(); k++) I.blob_at(pk->blob, from[k].off, buf + to[k].off, to[k].n, false, true);
        }
        return (int) n;
    }
    char * const st = I.keep_stage(n);
    if (st && part) memset(st, 0, n);
    for (const HsPiece & p : I.kv_pieces({{a, b, 0}}, a, b))
        CK(cudaMemcpyAsync((st ? st : buf) + p.off, p.p, p.n, cudaMemcpyDeviceToHost, 0));
    I.wait_device("a conversation's copies", I.wd_long());
    if (st) memcpy(buf, st, n);
    return (int) n;
}

int MKEngine::Impl::keep_ck(MKEngine & e, int id, int pos, char * buf, int cap, int * mtp_valid) {
    Impl & I = *e.p_;
    I.own_live();
    Parked * const pk = I.keep_entry(id);
    const Parked::Ck * c = nullptr;
    if (pk)
        for (const auto & k : pk->cks)
            if (k.pos == pos) c = &k;
    const int si = pk ? -1 : I.ck_find(pos);
    if (pos <= 0 || (pk ? !c : si < 0)) throw std::runtime_error("keep: no checkpoint at " + std::to_string(pos));
    const bool rings = pk ? c->ring_ok : I.ck[si].ring_ok;
    const size_t nb = I.ck_block_bytes(), n = I.ck_item_bytes(rings);
    if (!buf || cap < 0 || n > (size_t) cap) throw std::runtime_error("keep: the checkpoint takes " + std::to_string(n) + " bytes");
    if (pk) {
        I.blob_at(pk->blob, c->off, buf, n, false, true);
    } else {
        const CkSlot & s = I.ck[si];
        I.wait_device("a checkpoint's rows", I.wd_long()); // (its h rows are written by kernels of stream 0)
        if (s.pending) I.wait_event(s.ev, "a checkpoint's copies", I.wd_long());
        if (s.dmem) CK(cudaMemcpy(buf, s.mem, nb, cudaMemcpyDeviceToHost));
        else memcpy(buf, s.mem, nb);
        if (rings) memcpy(buf + nb, s.ring, I.ring_bytes_ck);
    }
    if (mtp_valid) *mtp_valid = std::min(pos, pk ? c->ctl.mtp_valid : I.ck[si].ctl.mtp_valid);
    return (int) n;
}

std::vector<int> MKEngine::Impl::keep_spans(MKEngine & e, int id) {
    const OwnPeek own(*e.p_);
    const Parked * const pk = e.p_->keep_entry(id);
    std::vector<int> v;
    for (const Span & s : pk ? pk->book.spans : e.p_->spans) v.insert(v.end(), {s.pos, s.nx, s.ny});
    return v;
}

void MKEngine::Impl::keep_put_rows(MKEngine & e, int a, int b, int upto, const char * buf, int n) {
    Impl & I = *e.p_;
    I.own_live();
    I.keep_entry(0);
    if (!I.seq.empty()) throw std::runtime_error("keep: the engine has a sequence (mk_reset first)");
    if (a < 0 || b <= a || upto <= a || upto > b || upto > I.ctx || a != (a ? I.keep_hi : 0))
        throw std::runtime_error("keep: rows " + std::to_string(a) + " .. " + std::to_string(upto) + " do not follow row " +
                                 std::to_string(I.keep_hi) + " of " + std::to_string(I.ctx));
    if (!buf || n < 0 || (size_t) n != I.kv_token_bytes() * (size_t) (b - a)) throw std::runtime_error("keep: rows of another size");
    if (I.hb.kvq8) {
        // a row saved with a smaller context, whose main buffers end earlier (kv_main_rows), is in its checkpoint's window ring alone: this
        // engine would read it from the main buffer once the window has moved on. Its scales are zeros, a written K row's never are
        const size_t sb = (HD / 32) * sizeof(__half), v0 = (size_t) (b - a) * (HD * I.hb.kvb[0][0] / 8);
        static const char zero[(HD / 32) * sizeof(__half)] = {};
        for (int p = a; p < std::min(upto, I.hb.kvn); p++)
            if (!memcmp(buf + v0 + (size_t) (p - a) * sb, zero, sb))
                throw std::runtime_error("keep: row " + std::to_string(p) + " was saved with a smaller context, which kept it in its window only");
    }
    if (a == 0) I.hs_quiesce();
    I.kv_note(a, upto); // (park copies)
    char * const st = I.keep_stage((size_t) n);
    if (st) memcpy(st, buf, (size_t) n);
    for (const HsPiece & p : I.kv_pieces({{a, b, 0}}, a, upto))
        CK(cudaMemcpyAsync(p.p, (st ? st : buf) + p.off, p.n, cudaMemcpyHostToDevice, 0));
    I.wait_device("a conversation's copies", I.wd_long());
    I.keep_hi = upto;
}

void MKEngine::Impl::keep_put(MKEngine & e, const std::vector<int> & toks, const std::vector<int> & grids, int mtp_valid,
                              const char * block, int n) {
    Impl & I = *e.p_;
    I.own_live();
    I.keep_entry(0);
    // everything the caller read from a file is checked before anything changes
    const int P = (int) std::min<size_t>(toks.size(), INT_MAX);
    if (!I.seq.empty()) throw std::runtime_error("keep: the engine has a sequence (mk_reset first)");
    if (P < 1 || P > I.keep_hi || P + 8 > I.ctx)
        throw std::runtime_error("keep: " + std::to_string(P) + " tokens with " + std::to_string(I.keep_hi) + " rows of " + std::to_string(I.ctx));
    if (I.exact && P % 32) throw std::runtime_error("keep: exact reuse resumes on the 32-token scan grid, not at " + std::to_string(P));
    if (mtp_valid < 0 || mtp_valid > P) throw std::runtime_error("keep: MTP rows to " + std::to_string(mtp_valid));
    check_ids(toks, 0);
    if (grids.size() % 3) throw std::runtime_error("keep: image positions come as (position, nx, ny)");
    std::vector<Span> sp;
    long long end = 0;
    for (size_t k = 0; k < grids.size(); k += 3) {
        const Span s{grids[k], grids[k + 1], grids[k + 2]};
        if (s.pos < end || s.pos >= P || s.nx <= 0 || s.ny <= 0 || (long long) s.nx * s.ny > I.ctx - s.pos)
            throw std::runtime_error("keep: an image outside the tokens, or images that overlap");
        end = s.pos + (long long) s.nx * s.ny;
        sp.push_back(s);
    }
    const size_t nb = I.ck_block_bytes();
    const bool rings = n >= 0 && (size_t) n != nb; // (exact reuse with a window: a checkpoint without its rings resumes another state)
    if (!block || n < 0 || (rings && (size_t) n != nb + I.ring_bytes_ck) || (!rings && I.ring_bytes_ck > 0))
        throw std::runtime_error("keep: a checkpoint of another size");
    if (!sp.empty()) I.rope_own_check();
    I.hs_quiesce();
    const int si = I.ck_assign({P}, P, P)[0];
    if (si < 0) throw std::runtime_error("keep: no checkpoint slot");
    CkSlot & s = I.ck[si];
    after_launch([&] {
        if (s.dmem) CK(cudaMemcpy(s.mem, block, nb, cudaMemcpyHostToDevice));
        else memcpy(s.mem, block, nb);
        if (rings) memcpy(s.ring, block + nb, I.ring_bytes_ck);
        s.ctl = I.hctl;
        s.ctl.n = s.ctl.dn_c = P;
        s.ctl.mtp_valid = mtp_valid;
        s.ring_ok = rings;
        s.pin = s.pending = false;
        s.pos = P;
        I.seq = toks;
        I.spans = sp;
        I.rope_sync();
        // (a window without its rings in the checkpoint: ck_restore makes all of it again from the main rows)
        I.kv_top = rings || I.hb.kvwin <= 0 ? P : P + I.hb.kvrc;
        I.ck_restore(si);
        I.dv_rebuild(P, I.spans);
    }, "a conversation's restore");
    I.keep_hi = 0;
}

namespace {
struct KeepCalls { // (addresses of Impl's private members, which only its own scope can name)
    std::string (*desc)(MKEngine &);
    int (*rows)(MKEngine &, int, int, int, char *, int);
    int (*ck)(MKEngine &, int, int, char *, int, int *);
    std::vector<int> (*spans)(MKEngine &, int);
    void (*put_rows)(MKEngine &, int, int, int, const char *, int);
    void (*put)(MKEngine &, const std::vector<int> &, const std::vector<int> &, int, const char *, int);
} keep_calls;
} // namespace

const bool MKEngine::Impl::keep_set = (keep_calls = {keep_desc, keep_rows, keep_ck, keep_spans, keep_put_rows, keep_put}, true);

namespace mkkeep { // capi.cpp's declarations
std::string desc(MKEngine & e) { return keep_calls.desc(e); }
int rows(MKEngine & e, int id, int a, int b, char * buf, int cap) { return keep_calls.rows(e, id, a, b, buf, cap); }
int ck(MKEngine & e, int id, int pos, char * buf, int cap, int * mtp_valid) { return keep_calls.ck(e, id, pos, buf, cap, mtp_valid); }
std::vector<int> spans(MKEngine & e, int id) { return keep_calls.spans(e, id); }
void put_rows(MKEngine & e, int a, int b, int upto, const char * buf, int n) { keep_calls.put_rows(e, a, b, upto, buf, n); }
void put(MKEngine & e, const std::vector<int> & toks, const std::vector<int> & grids, int mtp_valid, const char * block, int n) {
    keep_calls.put(e, toks, grids, mtp_valid, block, n);
}
} // namespace mkkeep
