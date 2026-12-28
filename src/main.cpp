#include "tensorforge.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Args{
    std::map<std::string,std::string> values;
    Args(int argc,char**argv){for(int i=2;i<argc;i+=2){std::string k=argv[i];if(k.size()<3||k.substr(0,2)!="--"||i+1>=argc||!values.emplace(k.substr(2),argv[i+1]).second)throw std::invalid_argument("expected unique --key value pairs");}}
    std::string get(const std::string&k,const std::string& fallback){auto it=values.find(k);if(it==values.end())return fallback;auto v=it->second;values.erase(it);return v;}
    std::size_t number(const std::string&k,std::size_t def,std::size_t min,std::size_t max){auto v=get(k,std::to_string(def));if(v.empty()||!std::all_of(v.begin(),v.end(),[](char c){return c>='0'&&c<='9';}))throw std::invalid_argument("invalid integer: "+k);std::size_t p;auto n=std::stoull(v,&p);if(p!=v.size()||n<min||n>max)throw std::invalid_argument("out of range: "+k);return std::size_t(n);}
    double real(const std::string&k,double def,double min,double max){auto v=get(k,std::to_string(def));std::size_t p;double n=std::stod(v,&p);if(p!=v.size()||!std::isfinite(n)||n<min||n>max)throw std::invalid_argument("invalid float: "+k);return n;}
    void done(){if(!values.empty())throw std::invalid_argument("unknown option --"+values.begin()->first);}
};
void metric(std::ostream&out,const tf::Metrics&m){out<<"{\"n\":"<<m.n<<",\"loss\":"<<m.loss<<",\"accuracy\":"<<m.accuracy<<"}";}
void usage(){std::cout<<R"(TensorForge — educational C++ decoder transformer
Commands:
  train [--epochs 12] [--batch 16] [--lr 0.003] [--seed 42]
        [--data-seed 42] [--dim 24] [--heads 3] [--hidden 48] [--layers 1]
        [--checkpoint build/model.ckpt] [--report artifacts/training.json]
  eval --checkpoint build/model.ckpt [--data-seed 42]
  infer --checkpoint build/model.ckpt --prefix "BOS S0 V6 S1 V1 S2 V3 ASK S0"
        [--temperature 0] [--top-k 3] [--seed 42]
  gradcheck [--seed 42]
  inspect --checkpoint build/model.ckpt
All data synthetic; the model predicts a single value token, not natural-language answers.
)";}
std::size_t parameter_count(const tf::Model&m){std::size_t n=0;for(auto&p:m.parameters())n+=p.value.size();return n;}
int train(Args&a){
    auto epochs=a.number("epochs",12,1,100),batch=a.number("batch",16,1,256),seed=a.number("seed",42,0,2147483647),ds=a.number("data-seed",42,0,2147483647);
    tf::Config cfg;cfg.dim=a.number("dim",24,4,128);cfg.heads=a.number("heads",3,1,8);cfg.hidden=a.number("hidden",48,4,512);cfg.layers=a.number("layers",1,1,4);
    auto lr=a.real("lr",.003,1e-6,.1);auto ck=a.get("checkpoint","build/model.ckpt"),rp=a.get("report","artifacts/training.json");a.done();
    tf::Model m(cfg,seed);auto d=tf::dataset(ds);std::mt19937_64 rng(seed+1);
    std::vector<std::size_t> order(d.train.size());std::iota(order.begin(),order.end(),0);
    // Simple non-contextual train-frequency baseline, padded Laplace prior.
    std::vector<double> freq(cfg.vocab,1.0);for(auto&e:d.train)freq[std::size_t(e.target)]++;int mode=int(std::max_element(freq.begin(),freq.end())-freq.begin());double sum=std::accumulate(freq.begin(),freq.end(),0.0);
    tf::Metrics majority{0,0,d.test.size()},last{0,0,d.test.size()};
    for(auto&e:d.test){majority.loss-=std::log(freq[std::size_t(e.target)]/sum);majority.accuracy+=e.target==mode;last.accuracy+=e.target==e.prefix[6];}
    majority.loss/=majority.n;majority.accuracy/=majority.n;last.accuracy/=last.n;
    const auto initial=tf::evaluate(m,d.test);
    std::vector<tf::Metrics> hist_train,hist_test;std::vector<double> times;
    auto start=std::chrono::steady_clock::now();
    for(std::size_t epoch=0;epoch<epochs;++epoch){
        auto tick=std::chrono::steady_clock::now();std::shuffle(order.begin(),order.end(),rng);
        for(std::size_t i=0;i<order.size();){std::size_t end=std::min(i+batch,order.size());m.zero_grad();for(auto j=i;j<end;++j){auto&e=d.train[order[j]];m.loss(e.prefix,e.target,true);}m.update(lr,end-i);i=end;}
        hist_train.push_back(tf::evaluate(m,d.train));hist_test.push_back(tf::evaluate(m,d.test));
        times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count());
        std::cout<<"epoch "<<epoch+1<<": train loss "<<std::fixed<<std::setprecision(4)<<hist_train.back().loss<<", test loss "<<hist_test.back().loss<<", held-out accuracy "<<std::setprecision(2)<<100*hist_test.back().accuracy<<"% ("<<times.back()<<"s)\n";
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();m.save(ck);
    std::ofstream f(rp);if(!f)throw std::runtime_error("cannot write report");f<<std::setprecision(10);
    f<<"{\n\"scope\":\"synthetic single-token key-value retrieval; grouped holdout\",\n\"model\":{\"dim\":"<<cfg.dim<<",\"heads\":"<<cfg.heads<<",\"hidden\":"<<cfg.hidden<<",\"layers\":"<<cfg.layers<<",\"parameters\":"<<parameter_count(m)<<",\"context\":"<<cfg.context<<"},\n";
    f<<"\"settings\":{\"model_seed\":"<<seed<<",\"data_seed\":"<<ds<<",\"epochs\":"<<epochs<<",\"batch\":"<<batch<<",\"learning_rate\":"<<lr<<",\"optimizer\":\"Adam clipped global gradient norm\",\"updates\":"<<m.steps()<<"},\n";
    f<<"\"initial_holdout\":";metric(f,initial);f<<",\n\"majority_with_laplace_prior\":";metric(f,majority);f<<",\n\"last_value_baseline_accuracy\":"<<last.accuracy<<",\n\"uniform_value_guess_expected_accuracy\":"<<1.0/8<<",\n\"history\":[\n";
    for(std::size_t i=0;i<epochs;++i){if(i)f<<",\n";f<<"{\"epoch\":"<<i+1<<",\"train\":";metric(f,hist_train[i]);f<<",\"holdout\":";metric(f,hist_test[i]);f<<",\"seconds\":"<<times[i]<<"}";}
    f<<"\n],\n\"total_seconds\":"<<elapsed<<"\n}\n";if(!f)throw std::runtime_error("report write failed");
    std::cout<<"Saved "<<ck<<" and "<<rp<<"; parameters "<<parameter_count(m)<<"; holdout "<<d.test.size()<<" examples; majority accuracy "<<majority.accuracy*100<<"%; recency "<<last.accuracy*100<<"%.\n";return 0;
}
int run(int argc,char**argv){
    if(argc<=1||std::string(argv[1])=="help"||std::string(argv[1])=="--help"){usage();return 0;}
    std::string cmd=argv[1];Args a(argc,argv);
    if(cmd=="train")return train(a);
    if(cmd=="gradcheck"){auto seed=a.number("seed",42,0,2147483647);a.done();tf::Model m(tf::Config{},seed);auto c=tf::gradient_check(m,tf::dataset(seed).train.front());std::cout<<std::setprecision(10)<<"{\"checks\":"<<c.count<<",\"max_absolute_error\":"<<c.max_absolute<<",\"max_relative_error\":"<<c.max_relative<<"}\n";return c.max_absolute<1e-5&&c.max_relative<1e-4?0:2;}
    if(cmd=="eval"||cmd=="inspect"||cmd=="infer"){
        auto ck=a.get("checkpoint","build/model.ckpt");
        if(cmd=="eval"){auto ds=a.number("data-seed",42,0,2147483647);a.done();auto m=tf::Model::load(ck);auto d=tf::dataset(ds);std::cout<<std::setprecision(10);metric(std::cout,tf::evaluate(m,d.test));std::cout<<'\n';return 0;}
        if(cmd=="inspect"){a.done();auto m=tf::Model::load(ck);const auto&c=m.config();std::cout<<"{\"parameters\":"<<parameter_count(m)<<",\"dim\":"<<c.dim<<",\"heads\":"<<c.heads<<",\"hidden\":"<<c.hidden<<",\"layers\":"<<c.layers<<",\"context\":"<<c.context<<",\"optimizer_updates\":"<<m.steps()<<"}\n";return 0;}
        auto pre=a.get("prefix","BOS S0 V6 S1 V1 S2 V3 ASK S0");double temp=a.real("temperature",0,0,5);auto seed=a.number("seed",42,0,2147483647);auto top=a.number("top-k",3,1,13);a.done();
        auto m=tf::Model::load(ck);auto ids=tf::tokenize(pre);
        if(ids.empty()||ids.size()>m.config().context)throw std::invalid_argument("prefix exceeds context or empty");
        auto l=m.logits(ids);std::mt19937_64 rng(seed);int answer=m.sample(ids,temp,top,rng);
        std::vector<int> order(l.size());std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](int x,int y){return l[x]>l[y];});
        double mx=l[order[0]],sum=0;for(double x:l)sum+=std::exp(x-mx);
        std::cout<<std::setprecision(8)<<"{\"mode\":\"synthetic_next_token\",\"answer\":\""<<tf::token_name(answer)<<"\",\"temperature\":"<<temp<<",\"top_scores\":[";
        for(std::size_t i=0;i<top;++i){if(i)std::cout<<',';int x=order[i];std::cout<<"{\"token\":\""<<tf::token_name(x)<<"\",\"probability\":"<<std::exp(l[x]-mx)/sum<<"}";}
        std::cout<<"]}\n";return 0;
    }
    throw std::invalid_argument("unknown command: "+cmd);
}
}
int main(int argc,char**argv){try{return run(argc,argv);}catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<'\n';return 1;}}
