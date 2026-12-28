#include "tensorforge.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
std::size_t checks=0;
void test(bool ok,const char* what){++checks;if(!ok)throw std::runtime_error(what);}
void near(double a,double b,double tolerance,const char* what){test(std::abs(a-b)<=tolerance,what);}
template<class F>void throws(F fn,const char* what){bool caught=false;try{fn();}catch(const std::exception&){caught=true;}test(caught,what);}
void operations(){
    tf::Tape t;auto*a=t.make(2,3,{1,2,3,4,5,6});auto*b=t.make(3,2,{7,8,9,10,11,12});auto*c=tf::matmul(t,a,b);
    test(c->v==tf::Vec({58,64,139,154}),"matmul known values");
    auto* x=t.make(1,3,{1000,1001,1002});auto*loss=tf::cross_entropy(t,x,0,2);near(loss->v[0],std::log(std::exp(-2)+std::exp(-1)+1),1e-10,"stable cross entropy");t.backward(loss);
    near(x->g[0]+x->g[1]+x->g[2],0,1e-12,"CE gradient conservation");test(x->g[2]<0,"CE target gradient sign");
    auto*g=t.make(1,3,{1,1,1});auto*beta=t.make(1,3,{0,0,0});auto*n=tf::layernorm(t,a,g,beta);near(n->v[0]+n->v[1]+n->v[2],0,1e-10,"layernorm row zero mean");
    throws([&]{tf::matmul(t,a,a);},"bad matmul dimensions rejected");throws([&]{tf::cross_entropy(t,x,0,3);},"bad CE target rejected");
}
void masking(){
    tf::Tape t;auto*q=t.make(3,2,{1,2,3,4,5,6});auto*k=t.make(3,2,{1,2,3,4,5,6});auto*v=t.make(3,2,{11,17,23,29,31,37});
    auto*o=tf::causal_attention(t,q,k,v,2);near(o->v[0],11,1e-12,"first token sees only first key");near(o->v[1],17,1e-12,"second head masked");
    auto* v2=t.make(3,2,{11,17,23,29,999,-999});auto*o2=tf::causal_attention(t,q,k,v2,2);
    for(int i=0;i<4;++i)near(o->v[i],o2->v[i],1e-12,"future values cannot influence past");
    tf::Model m;tf::Tape t1,t2;std::vector<tf::Node*> p1,p2;auto*a=m.forward(t1,{0,1,6,2,7},p1);auto*b=m.forward(t2,{0,1,6,2,12},p2);
    for(std::size_t i=0;i<4*a->cols;++i)near(a->v[i],b->v[i],1e-12,"whole transformer causal invariance");
}
void data(){
    auto d=tf::dataset(42);test(d.train.size()==1230&&d.test.size()==306,"split sizes");
    std::set<std::vector<int>> train;for(auto&e:d.train)train.insert(std::vector<int>(e.prefix.begin(),e.prefix.begin()+7));
    for(auto&e:d.test){test(!train.count(std::vector<int>(e.prefix.begin(),e.prefix.begin()+7)),"no value triple leakage");test(e.target==e.prefix[2*(e.prefix.back())],"target matches slot");}
    auto d2=tf::dataset(42);test(d.train.front().prefix==d2.train.front().prefix,"seed reproducibility");
    test(tf::tokenize("BOS S1 V2 ASK S1")==std::vector<int>({0,2,7,4,2}),"tokenization");
    throws([]{tf::tokenize("hello");},"unknown token rejected");
}
void model(){
    tf::Config cfg;cfg.dim=8;cfg.heads=2;cfg.hidden=12;tf::Model m(cfg,123);auto d=tf::dataset(42);auto e=d.train.front();
    auto c=tf::gradient_check(m,e,18,4);std::cout<<"gradient: "<<c.count<<" coordinates, max absolute "<<c.max_absolute<<", relative "<<c.max_relative<<'\n';
    test(c.count==4*m.parameters().size(),"gradient check samples every parameter");test(c.max_absolute<1e-5&&c.max_relative<1e-4,"analytic gradients agree with central difference");
    auto l0=m.loss(e.prefix,e.target);for(int i=0;i<20;++i){m.zero_grad();m.loss(e.prefix,e.target,true);m.update(.01,1);}test(m.loss(e.prefix,e.target)<l0/3,"training reduces repeated-example loss");
    auto logits=m.logits(e.prefix);const auto file="build/test_checkpoint.ckpt";m.save(file);auto restored=tf::Model::load(file);test(restored.steps()==m.steps(),"optimizer step preserved");test(restored.logits(e.prefix)==logits,"checkpoint round-trip exact");
    m.loss(e.prefix,e.target,true);restored.loss(e.prefix,e.target,true);m.update(.01,1);restored.update(.01,1);test(restored.logits(e.prefix)==m.logits(e.prefix),"optimizer moment restoration preserves next update");
    std::mt19937_64 r1(3),r2(3);for(int i=0;i<10;++i)test(restored.sample(e.prefix,.8,3,r1)==restored.sample(e.prefix,.8,3,r2),"seeded sampling reproducible");test(restored.sample(e.prefix,0,3,r1)==restored.predict(e.prefix),"zero temperature greedy");
    {std::ofstream f(file,std::ios::app);f<<"garbage";}throws([&]{tf::Model::load(file);},"corrupt checkpoint rejected");std::filesystem::remove(file);
    throws([&]{m.loss({},5);},"empty context rejected");throws([&]{m.loss({99},5);},"invalid token rejected");throws([&]{m.loss(std::vector<int>(100,0),5);},"oversized context rejected");
    cfg.layers=2;tf::Model two(cfg,17);auto tcheck=tf::gradient_check(two,e,13,2);test(tcheck.count==2*two.parameters().size()&&tcheck.max_absolute<1e-5&&tcheck.max_relative<1e-4,"two-layer gradients");
    cfg.heads=3;throws([&]{tf::Model bad(cfg);},"invalid head division rejected");
}
}
int main(){try{operations();masking();data();model();std::cout<<"PASS "<<checks<<" checks across numerical operations, causal masking, grouped split, gradient check, optimization and checkpointing.\n";return 0;}catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<" after "<<checks<<" checks\n";return 1;}}
