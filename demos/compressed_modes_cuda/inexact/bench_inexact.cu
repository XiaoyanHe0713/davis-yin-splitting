// Compile as one CUDA C++17 translation unit with the previous benchmark sources
// on the include path. Keep its warm-up, energy reference, and target definitions.
#define CM_COUNT_WORK
#define main original_compressed_modes_main
#include "bench.cu"
#undef main
#include "riem.cuh"
#include "certified.cuh"
#include <array>

namespace riem_bench {
static_assert(Riem::inner_limit==Certified::inner_limit,"match the safety caps");
const std::array<const char*,6> method_names{"Residual","Residual-AA","ManPG-Ada","SOC","Certified","Certified-AA"};

struct Arm {
    std::unique_ptr<Riem> riem;
    std::unique_ptr<Certified> certified;
    std::unique_ptr<ManPG> manpg;
    std::unique_ptr<SOC> soc;

    Arm(CM& c, int index, const double* x) {
        switch (index) {
        case 0: case 1: riem=std::make_unique<Riem>(c,x,index==1); break;
        case 4: case 5: certified=std::make_unique<Certified>(c,x,index==5); break;
        case 2: manpg=std::make_unique<ManPG>(c,x); break;
        case 3: soc=std::make_unique<SOC>(c,x); break;
        default: throw std::invalid_argument("invalid arm");
        }
    }
    bool step() {
        if (certified) return certified->step();
        if (riem) return riem->step();
        if (manpg) return manpg->step();
        return soc->step();
    }
    const double* point() const {
        if (certified) return certified->point();
        if (riem) return riem->point();
        if (manpg) return manpg->point();
        return soc->point();
    }
    std::string stop_reason() const {
        if (certified) return certified->failure;
        if (riem) return riem->failure;
        if (manpg) return manpg->failure;
        return "SOC stopped";
    }
};

struct Work {
    long long hx=0, polar=0, fft_pairs=-1, inner=-1, cap_hits=-1;
    long long accepted=-1, rejected=-1, backtracks=-1, checks=-1;
    double worst_ratio=0, last_error=0, last_drop=0;
    void read(const CM& c, long long hx0, long long polar0, const Arm* a) {
        hx=c.hx_calls-hx0;
        polar=c.polar_calls-polar0;
        if (!a) return;
        if (a->certified) {
            checks=a->certified->certificate_checks;
            worst_ratio=a->certified->max_accepted_ratio;
            last_error=a->certified->last_error;
            last_drop=a->certified->last_drop;
        }
        const Riem* tangent=a->certified ? static_cast<const Riem*>(a->certified.get()) : a->riem.get();
        if (tangent) {
            inner=tangent->inner_rounds;
            cap_hits=tangent->inner_cap_hits;
            accepted=tangent->aa_accepted;
            rejected=tangent->aa_rejected;
            backtracks=tangent->backtracks;
        }
        if (a->manpg) backtracks=a->manpg->backtracks;
        if (a->soc) fft_pairs=a->soc->iterations;
    }
};
constexpr char work_header[]="hx_calls,polar_calls,fft_pairs,inner_rounds,inner_cap_hits,aa_accepted,aa_rejected,backtracks,certificate_checks,max_accepted_ratio,last_error,last_drop";
std::ostream& operator<<(std::ostream& out,const Work& w) {
    out<<w.hx<<','<<w.polar;
    for (auto value:{w.fft_pairs,w.inner,w.cap_hits,w.accepted,w.rejected,w.backtracks}) {
        out<<',';
        if (value>=0) out<<value;
    }
    if (w.checks>=0) out<<','<<w.checks<<','<<w.worst_ratio<<','<<w.last_error<<','<<w.last_drop;
    else out<<",,,,";
    return out;
}

struct End {
    std::string status="iteration_cap", detail;
    int updates=0, first_stationary=-1, first_energy=-1;
    double seconds=0;
    Measure m;
    Work work;
};

void write_frame(const fs::path& path,const std::vector<double>& x) {
    std::ofstream fout(path,std::ios::binary);
    fout.write(reinterpret_cast<const char*>(x.data()),sizeof(double)*x.size());
    fout.close();
    if (!fout) throw std::runtime_error("failed to write "+path.string());
}

std::vector<double> read_start(const fs::path& path,size_t count) {
    if (fs::file_size(path)!=count*sizeof(double))
        throw std::runtime_error("wrong frozen starting frame size: "+path.string());
    std::vector<double> x(count);
    std::ifstream input(path,std::ios::binary);
    input.read(reinterpret_cast<char*>(x.data()),count*sizeof(double));
    if (!input) throw std::runtime_error("could not read "+path.string());
    return x;
}

End trial(CM& c,CM& checker,ManPGVerifier& verifier,const double* start,int arm,
          int budget,double time_cap,double ceiling,const std::string& key,
          std::ostream& checkpoints,const fs::path& frame) {
    End e;
    std::unique_ptr<Arm> solver;
    int flat=0;
    // The verifier has its own CM, so its H applications never enter solver work.
    const long long hx0=c.hx_calls,polar0=c.polar_calls;
    ck(cudaDeviceSynchronize());
    const auto begin=Clock::now();
    try {
        solver=std::make_unique<Arm>(c,arm,start);
        for (int k=0;;++k) {
            e.updates=k;
            const bool active=k==0 || solver->step();
            // Check elapsed wall time between all outer updates. Charge the full
            // final update and certify its endpoint, including any time overshoot.
            if (active && k%checkpoint_stride && k<budget && elapsed(begin)<time_cap)
                continue;
            const double* x=solver->point();
            Measure current{checker.obj(x),verifier.evaluate(x),checker.feasibility(x)};
            ck(cudaDeviceSynchronize());
            e.seconds=elapsed(begin);
            if (!std::isfinite(current.objective) || !std::isfinite(current.stationarity)
                || !std::isfinite(current.feasibility))
                throw std::runtime_error("nonfinite common checkpoint");
            const bool feasible=current.feasibility<=feas_target;
            const bool stationary=feasible && current.stationarity<=station_target;
            const bool low_energy=feasible && current.objective<=ceiling;
            if (stationary && e.first_stationary<0) e.first_stationary=k;
            if (low_energy && e.first_energy<0) e.first_energy=k;
            flat=stable(current.objective,e.m.objective,1e-12) &&
                 stable(current.stationarity,e.m.stationarity,1e-9) ? flat+1 : 0;
            e.m=current;
            e.work.read(c,hx0,polar0,solver.get());
            checkpoints<<key<<','<<k<<','<<e.seconds<<','<<current.objective<<','
                       <<current.stationarity<<','<<current.feasibility<<','<<e.work<<'\n';
            if (stationary && low_energy) { e.status="pass"; break; }
            if (!active) { e.status="solver_stop"; e.detail=solver->stop_reason(); break; }
            if (e.seconds>=time_cap) { e.status="time_cap"; break; }
            if (k==budget) break;
            if (flat>=6) { e.status="stalled"; break; }
        }
    } catch (const std::exception& ex) {
        e.status="numerical_error";e.detail=ex.what();e.m=Measure{};
        e.seconds=elapsed(begin);
    }
    e.work.read(c,hx0,polar0,solver.get());
    // Store a start even when a constructor fails; otherwise keep the last available output.
    try {
        std::vector<double> host(c.N);
        ck(cudaMemcpy(host.data(),solver?solver->point():start,sizeof(double)*c.N,
                      cudaMemcpyDeviceToHost));
        write_frame(frame,host);
    } catch(const std::exception& ex) {
        e.status="numerical_error";e.detail+=" export: ";e.detail+=ex.what();
    }
    for (char& ch:e.detail) if (ch==',' || ch=='\n' || ch=='\r') ch=' ';
    return e;
}

void run(const fs::path& out,const std::vector<int>& sizes,const std::vector<int>& seeds,
         int repeats,int budget,double wall_seconds) {
    if (budget<1 || repeats<1 || !(wall_seconds>0) || !std::isfinite(wall_seconds))
        throw std::invalid_argument("invalid benchmark budget");
    if (fs::exists(out/"trials.csv")) throw std::runtime_error("use a fresh output directory");
    fs::create_directories(out/"frames");fs::create_directories(out/"starts");
    std::ofstream rows(out/"trials.csv"),history(out/"checkpoints.csv");
    rows.exceptions(std::ios::badbit|std::ios::failbit);
    history.exceptions(std::ios::badbit|std::ios::failbit);
    const std::string key_header="n,p,seed,repeat,method";
    rows<<key_header<<",status,iterations,seconds,objective,stationarity,feasibility,energy_target,start_hash,mu,stationarity_target,feasibility_target,stationary_at,energy_at,"<<work_header<<",detail\n";
    history<<key_header<<",iterations,seconds,objective,stationarity,feasibility,"<<work_header<<'\n';
    rows<<std::setprecision(17);history<<std::setprecision(17);
    cudaDeviceProp dev;ck(cudaGetDeviceProperties(&dev,0));
    std::cout<<"GPU "<<dev.name<<" | common check every "<<checkpoint_stride<<" outer updates"<<std::endl;
    for (size_t ni=0;ni<sizes.size();++ni) {
        int n=sizes[ni];
        CM c(n,P,weight),checker(n,P,weight);
        ManPGVerifier verifier(checker);
        Buf x0(c.N);
        double ceiling=1.05*reference_energy(n,P,weight);
        for (size_t si=0;si<seeds.size();++si) {
            int seed=seeds[si];
            auto suffix=std::to_string(n)+"_"+std::to_string(seed);
            auto host=seed<=33 ? read_start(fs::path("fixed_starts")/(suffix+".bin"),c.N)
                               : starting_frame(n,P,seed);
            auto hash=start_hash(host);
            write_frame(out/"starts"/(suffix+".bin"),host);
            ck(cudaMemcpy(x0.d,host.data(),c.N*sizeof(double),cudaMemcpyHostToDevice));
            if (si==0) {
                for (int i=0;i<6;++i) {
                    try {
                        Arm warm(c,i,x0.d);
                        for (int k=0;k<4;++k) if (!warm.step()) break;
                        (void)verifier.evaluate(warm.point());
                    } catch(const std::exception& ex) {
                        std::cout<<"Warm-up "<<method_names[i]<<" encountered "<<ex.what()<<std::endl;
                    }
                }
                ck(cudaDeviceSynchronize());
            }
            for (int rep=1;rep<=repeats;++rep) {
                for (int j=0;j<6;++j) {
                    int i=static_cast<int>((ni+si+(rep%2?j:5-j))%6);
                    const char* name=method_names[i];
                    std::ostringstream key;key<<n<<','<<P<<','<<seed<<','<<rep<<','<<name;
                    auto frame=out/"frames"/(suffix+"_"+std::to_string(rep)+"_"+name+".bin");
                    auto e=trial(c,checker,verifier,x0.d,i,budget,wall_seconds,ceiling,key.str(),history,frame);
                    rows<<key.str()<<','<<e.status<<','<<e.updates<<','<<e.seconds<<','
                        <<e.m.objective<<','<<e.m.stationarity<<','<<e.m.feasibility<<','
                        <<ceiling<<','<<hash<<','<<weight<<','<<station_target<<','<<feas_target<<','
                        <<e.first_stationary<<','<<e.first_energy<<','<<e.work<<','<<e.detail<<'\n';
                    rows.flush();history.flush();
                    std::cout<<key.str()<<" "<<e.status<<" k="<<e.updates<<" t="<<e.seconds
                             <<" F="<<e.m.objective<<" R="<<e.m.stationarity<<" "<<e.detail<<std::endl;
                }
            }
        }
    }
}
} // namespace riem_bench

int main(int argc,char** argv) {
    if(argc!=7) {
        std::cerr<<"usage: cm OUTDIR N_LIST SEED_LIST REPEATS MAX_UPDATES WALL_SECONDS\n";
        return 2;
    }
    try {
        riem_bench::run(argv[1],list(argv[2]),list(argv[3]),std::stoi(argv[4]),
                        std::stoi(argv[5]),std::stod(argv[6]));
        return 0;
    } catch(const std::exception& ex) {
        std::cerr<<ex.what()<<std::endl;
        return 1;
    }
}

