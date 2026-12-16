#include "core.cuh"
#include "split.cuh"
#include "manpg.cuh"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr int P = 4, checkpoint_stride = 25, handoff = 50;
constexpr double weight = 0.1, station_target = 1e-3, feas_target = 1e-9;
const char* names[] = {"DYS","AA-DYS","ManPG-Ada","SOC","AA-DYS+ManPG-Ada"};

double elapsed(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now()-from).count();
}

std::vector<double> starting_frame(int n, int p, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal;
    std::vector<double> x(n*p);
    for (int j=0; j<p; ++j) {
        double* v = x.data()+n*j;
        for (int i=0;i<n;++i) v[i]=normal(rng);
        for (int pass=0;pass<2;++pass) for (int k=0;k<j;++k) {
            const double* q=x.data()+k*n;
            double dot=std::inner_product(q,q+n,v,0.0);
            for (int i=0;i<n;++i) v[i]-=dot*q[i];
        }
        const double norm=std::sqrt(std::inner_product(v,v+n,v,0.0));
        for (int i=0;i<n;++i) v[i]/=norm;
    }
    return x;
}

std::string start_hash(const std::vector<double>& x) {
    uint64_t h=14695981039346656037ULL;
    const auto* bytes=reinterpret_cast<const unsigned char*>(x.data());
    for (size_t j=0;j<x.size()*sizeof(double);++j) { h^=bytes[j]; h*=1099511628211ULL; }
    std::ostringstream out;out<<std::hex<<std::setfill('0')<<std::setw(16)<<h;
    return out.str();
}

// p translated disjoint unit columns are feasible. Select the lowest energy
// among these explicit raised-cosine bumps, independent of every solver.
double reference_energy(int n, int p, double mu) {
    const double pi=std::acos(-1.0), scale=0.5*std::pow(n/50.,2);
    double best=std::numeric_limits<double>::infinity();
    for(int w=1;w<=n/p;++w) {
        double sq=0, variation=0, l1=0, previous=0;
        for(int j=1;j<=w;++j) {
            double value=1-std::cos(2*pi*j/(w+1.0));
            sq+=value*value; l1+=value;
            variation+=(value-previous)*(value-previous);previous=value;
        }
        variation+=previous*previous;
        best=std::min(best,p*(scale*variation/sq+mu*l1/std::sqrt(sq)));
    }
    return best;
}

struct Measure { double objective=NAN, stationarity=NAN, feasibility=NAN; };
struct Trial {
    std::string status="iteration_cap",detail;
    int updates=0,first_stationary=-1,first_energy=-1,switch_at=-1,aa_accept=0,aa_reject=0;
    double seconds=0;
    Measure end;
};

struct Solver {
    CM& c;
    int arm;
    std::unique_ptr<DYS> dys;
    std::unique_ptr<SOC> soc;
    std::unique_ptr<ManPG> man;
    Solver(CM& context,int method,const double* start):c(context),arm(method) {
        if(arm==2) man=std::make_unique<ManPG>(c,start);
        else if(arm==3) soc=std::make_unique<SOC>(c,start);
        else dys=std::make_unique<DYS>(c,start,arm!=0);
    }
    const double* point() const {
        if(man) return man->point();
        if(soc) return soc->point();
        return dys->point();
    }
    bool step() {
        if(man) return man->step();
        if(soc) return soc->step();
        return dys->step();
    }
    void switch_to_manpg() {
        man=std::make_unique<ManPG>(c,dys->point());
        dys.reset();
    }
};

bool stable(double a,double b,double tol) {
    return std::abs(a-b)<=tol*(1+std::abs(b));
}

Trial solve_trial(CM& c,ManPGVerifier& verifier,int arm,const double* X0,
                  int budget,double time_cap,double e_target,const std::string& key,
                  std::ostream& history,const fs::path& frame_path) {
    Trial r;
    ck(cudaDeviceSynchronize());
    const auto start=Clock::now();
    std::unique_ptr<Solver> solver;
    int flat=0;
    try {
        solver=std::make_unique<Solver>(c,arm,X0);
        for(;;) {
            bool alive=true;
            if(r.updates>0) alive=solver->step();
            if(r.updates%checkpoint_stride==0 || r.updates==budget || !alive) {
                auto* x=solver->point();
                Measure m{c.obj(x),verifier.evaluate(x),c.feasibility(x)};
                ck(cudaDeviceSynchronize());
                const double seconds=elapsed(start);
                if(!std::isfinite(m.objective)||!std::isfinite(m.stationarity)||!std::isfinite(m.feasibility))
                    throw std::runtime_error("nonfinite common check");
                const bool stationary=m.stationarity<=station_target && m.feasibility<=feas_target;
                const bool energy=m.objective<=e_target && m.feasibility<=feas_target;
                if(stationary&&r.first_stationary<0)r.first_stationary=r.updates;
                if(energy&&r.first_energy<0)r.first_energy=r.updates;
                history<<key<<','<<r.updates<<','<<seconds<<','<<m.objective<<','<<m.stationarity<<','<<m.feasibility<<'\n';
                const bool stationary_plateau=stable(m.objective,r.end.objective,1e-12)
                     &&stable(m.stationarity,r.end.stationarity,1e-9);
                flat=stationary_plateau?flat+1:0;
                r.end=m;
                if(stationary&&energy) { r.status="pass";break; }
                if(!alive) {r.status="solver_stop";r.detail=solver->man?solver->man->failure:"nonfinite splitting step";break;}
                if(seconds>=time_cap){r.status="time_cap";break;}
                if(r.updates==budget)break;
                if(flat>=6 && (arm!=4 || r.switch_at>=0)){r.status="stalled";break;}
                if(arm==4 && r.updates==handoff) {
                    r.aa_accept=solver->dys->accepted; r.aa_reject=solver->dys->rejected;
                    solver->switch_to_manpg();r.switch_at=r.updates;flat=0;
                }
            }
            ++r.updates;
        }
        ck(cudaDeviceSynchronize());
        r.seconds=elapsed(start);
    } catch(const std::exception& ex) {
        r.status="numerical_error";r.seconds=elapsed(start);r.detail=ex.what();
        r.end=Measure{};
    }
    if(!solver)return r;
    if(solver->dys){r.aa_accept=solver->dys->accepted;r.aa_reject=solver->dys->rejected;}
    try {
        std::vector<double> host(c.N);
        ck(cudaMemcpy(host.data(),solver->point(),sizeof(double)*c.N,cudaMemcpyDeviceToHost));
        std::ofstream frame(frame_path,std::ios::binary);
        frame.write(reinterpret_cast<const char*>(host.data()),sizeof(double)*c.N);
        if(!frame)throw std::runtime_error("could not export final frame");
    } catch(const std::exception& ex) {
        r.status="numerical_error";r.detail+=std::string(" frame export: ")+ex.what();
    }
    for(char& a:r.detail) if(a==','||a=='\n'||a=='\r')a=' ';
    return r;
}

std::vector<int> list(const char* v) {
    std::stringstream in(v);std::string part;std::vector<int> result;
    while(std::getline(in,part,','))result.push_back(std::stoi(part));
    if(result.empty()) throw std::runtime_error("empty list");
    return result;
}

int main(int argc,char**argv) {
    try {
        if(argc!=7) {std::cerr<<"usage: cm OUTDIR N_LIST SEED_LIST REPEATS MAX_UPDATES WALL_SECONDS\n";return 2;}
        const fs::path out=argv[1];auto sizes=list(argv[2]),seeds=list(argv[3]);
        const int repeats=std::stoi(argv[4]),budget=std::stoi(argv[5]);
        const double time_cap=std::stod(argv[6]);
        if(repeats<1||budget<1||!(time_cap>0))throw std::runtime_error("invalid benchmark budget");
        fs::create_directories(out/"frames");
        fs::create_directories(out/"starts");
        if(fs::exists(out/"trials.csv")) throw std::runtime_error("use a fresh output directory");
        std::ofstream rows(out/"trials.csv"),history(out/"checkpoints.csv");
        const std::string keys="n,p,seed,repeat,method";
        rows<<keys<<",status,iterations,seconds,objective,stationarity,feasibility,energy_target,start_hash,mu,stationarity_target,feasibility_target,stationary_at,energy_at,switched_at,aa_accepted,aa_rejected,detail\n";
        history<<keys<<",iterations,seconds,objective,stationarity,feasibility\n";
        rows<<std::setprecision(17);history<<std::setprecision(17);
        cudaDeviceProp device;ck(cudaGetDeviceProperties(&device,0));
        std::cout<<"GPU "<<device.name<<"; common feasibility="<<feas_target<<", stationarity="<<station_target<<"; check interval "<<checkpoint_stride<<std::endl;
        for(int n:sizes) {
            CM c(n,P,weight);ManPGVerifier verifier(c);
            Buf x0(c.N);const double target=1.05*reference_energy(n,P,weight);
            for(size_t si=0;si<seeds.size();++si) {
                int seed=seeds[si]; auto host=starting_frame(n,P,seed);auto hash=start_hash(host);
                ck(cudaMemcpy(x0.d,host.data(),sizeof(double)*c.N,cudaMemcpyHostToDevice));
                std::ofstream startfile(out/"starts"/(std::to_string(n)+"_"+std::to_string(seed)+".bin"),std::ios::binary);
                startfile.write(reinterpret_cast<const char*>(host.data()),sizeof(double)*c.N);
                if(!startfile)throw std::runtime_error("could not write start");
                if(si==0) {
                    for(int arm:{0,1,2,3}) {
                        try {
                            Solver warm(c,arm,x0.d);for(int i=0;i<4;++i)if(!warm.step())break;
                            (void)verifier.evaluate(warm.point());
                        } catch(const std::exception& ex) {
                            std::cout<<"Warm-up "<<names[arm]<<" encountered "<<ex.what()<<std::endl;
                        }
                    }
                    ck(cudaDeviceSynchronize());
                }
                for(int rep=1;rep<=repeats;++rep) for(int j=0;j<5;++j) {
                    int offset=(int(si)+int(std::find(sizes.begin(),sizes.end(),n)-sizes.begin()))%5;
                    int arm=(rep%2?offset+j:offset+4-j)%5;
                    std::ostringstream key;key<<n<<','<<P<<','<<seed<<','<<rep<<','<<names[arm];
                    std::string filename=std::to_string(n)+"_"+std::to_string(seed)+"_"+std::to_string(rep)+"_"+names[arm]+".bin";
                    auto r=solve_trial(c,verifier,arm,x0.d,budget,time_cap,target,key.str(),history,out/"frames"/filename);
                    rows<<key.str()<<','<<r.status<<','<<r.updates<<','<<r.seconds<<','<<r.end.objective<<','<<r.end.stationarity<<','<<r.end.feasibility<<','<<target<<','<<hash<<','<<weight<<','<<station_target<<','<<feas_target<<','<<r.first_stationary<<','<<r.first_energy<<','<<r.switch_at<<','<<r.aa_accept<<','<<r.aa_reject<<','<<r.detail<<'\n';
                    rows.flush();history.flush();
                    std::cout<<key.str()<<" "<<r.status<<" k="<<r.updates<<" t="<<r.seconds<<" F="<<r.end.objective<<" R="<<r.end.stationarity<<" "<<r.detail<<std::endl;
                }
            }
        }
    }catch(const std::exception& ex){std::cerr<<ex.what()<<std::endl;return 1;}
    return 0;
}

