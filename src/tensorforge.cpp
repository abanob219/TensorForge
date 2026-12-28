#include "tensorforge.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tf {
static void require(bool b,const char* s){if(!b)throw std::invalid_argument(s);}
static std::size_t idx(std::size_t i,std::size_t j,std::size_t n){return i*n+j;}
Node::Node(std::size_t r,std::size_t c,Vec value):rows(r),cols(c),v(std::move(value)),g(r*c,0){require(r>0&&c>0&&v.size()==r*c,"node shape mismatch");}
Node* Tape::make(std::size_t r,std::size_t c,Vec v,std::function<void()> fn){
    nodes.emplace_back(std::make_unique<Node>(r,c,std::move(v)));
    auto* o=nodes.back().get();o->propagate=std::move(fn);return o;
}
void Tape::backward(Node* scalar){
    require(scalar->v.size()==1,"backward requires scalar");for(auto& n:nodes)std::fill(n->g.begin(),n->g.end(),0);
    scalar->g[0]=1;for(auto it=nodes.rbegin();it!=nodes.rend();++it)if((*it)->propagate)(*it)->propagate();
}
Node* matmul(Tape&t,Node*a,Node*b){
    require(a->cols==b->rows,"matmul shape");const auto r=a->rows,k=a->cols,c=b->cols;
    Vec y(r*c,0);for(std::size_t i=0;i<r;++i)for(std::size_t p=0;p<k;++p){double x=a->v[idx(i,p,k)];
        for(std::size_t j=0;j<c;++j)y[idx(i,j,c)]+=x*b->v[idx(p,j,c)];}
    auto*o=t.make(r,c,std::move(y));o->propagate=[=]{
        for(std::size_t i=0;i<r;++i)for(std::size_t p=0;p<k;++p){
            double av=a->v[idx(i,p,k)],sum=0;
            for(std::size_t j=0;j<c;++j){const double g=o->g[idx(i,j,c)];sum+=g*b->v[idx(p,j,c)];b->g[idx(p,j,c)]+=av*g;}
            a->g[idx(i,p,k)]+=sum;
        }};return o;
}
Node* add(Tape&t,Node*a,Node*b){
    require(a->rows==b->rows&&a->cols==b->cols,"add shape");Vec y=a->v;for(std::size_t j=0;j<y.size();++j)y[j]+=b->v[j];
    auto*o=t.make(a->rows,a->cols,std::move(y));o->propagate=[=]{for(std::size_t j=0;j<o->g.size();++j){a->g[j]+=o->g[j];b->g[j]+=o->g[j];}};return o;
}
Node* bias(Tape&t,Node*a,Node*b){
    require(b->rows==1&&a->cols==b->cols,"bias shape");Vec y=a->v;const auto r=a->rows,c=a->cols;
    for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<c;++j)y[idx(i,j,c)]+=b->v[j];
    auto*o=t.make(r,c,std::move(y));o->propagate=[=]{for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<c;++j){double g=o->g[idx(i,j,c)];a->g[idx(i,j,c)]+=g;b->g[j]+=g;}};return o;
}
Node* embed(Tape&t,Node*tok,Node*pos,const std::vector<int>&ids){
    require(!ids.empty()&&ids.size()<=pos->rows&&tok->cols==pos->cols,"embedding shape");
    const auto r=ids.size(),d=tok->cols;Vec y(r*d);
    for(std::size_t i=0;i<r;++i){require(ids[i]>=0&&std::size_t(ids[i])<tok->rows,"token outside vocabulary");
        for(std::size_t j=0;j<d;++j)y[idx(i,j,d)]=tok->v[idx(std::size_t(ids[i]),j,d)]+pos->v[idx(i,j,d)];}
    auto*o=t.make(r,d,std::move(y));o->propagate=[=]{for(std::size_t i=0;i<r;++i)for(std::size_t j=0;j<d;++j){
        double g=o->g[idx(i,j,d)];tok->g[idx(std::size_t(ids[i]),j,d)]+=g;pos->g[idx(i,j,d)]+=g;}};return o;
}
Node* layernorm(Tape&t,Node*x,Node*gamma,Node*beta){
    require(gamma->rows==1&&beta->rows==1&&gamma->cols==x->cols&&beta->cols==x->cols,"layernorm shape");
    const auto r=x->rows,d=x->cols;Vec norm(r*d),inv(r),y(r*d);
    for(std::size_t i=0;i<r;++i){double mean=0,var=0;for(std::size_t j=0;j<d;++j)mean+=x->v[idx(i,j,d)];mean/=double(d);
        for(std::size_t j=0;j<d;++j){double z=x->v[idx(i,j,d)]-mean;var+=z*z;}inv[i]=1/std::sqrt(var/double(d)+1e-5);
        for(std::size_t j=0;j<d;++j){auto k=idx(i,j,d);norm[k]=(x->v[k]-mean)*inv[i];y[k]=norm[k]*gamma->v[j]+beta->v[j];}}
    auto*o=t.make(r,d,std::move(y));o->propagate=[=,norm=std::move(norm),inv=std::move(inv)]{
        for(std::size_t i=0;i<r;++i){double m=0,mn=0;
            for(std::size_t j=0;j<d;++j){auto k=idx(i,j,d);double g=o->g[k],gn=g*gamma->v[j];gamma->g[j]+=g*norm[k];beta->g[j]+=g;m+=gn;mn+=gn*norm[k];}
            m/=double(d);mn/=double(d);
            for(std::size_t j=0;j<d;++j){auto k=idx(i,j,d);x->g[k]+=inv[i]*(o->g[k]*gamma->v[j]-m-norm[k]*mn);}}
    };return o;
}
Node* gelu(Tape&t,Node*x){
    constexpr double c=0.7978845608028654,b=0.044715;Vec y(x->v.size()),der(y.size());
    for(std::size_t k=0;k<y.size();++k){double z=x->v[k],u=std::tanh(c*(z+b*z*z*z));y[k]=0.5*z*(1+u);der[k]=0.5*(1+u)+0.5*z*(1-u*u)*c*(1+3*b*z*z);}
    auto*o=t.make(x->rows,x->cols,std::move(y));o->propagate=[=,der=std::move(der)]{for(std::size_t k=0;k<der.size();++k)x->g[k]+=o->g[k]*der[k];};return o;
}
Node* causal_attention(Tape&t,Node*q,Node*k,Node*v,std::size_t heads){
    require(q->rows==k->rows&&q->rows==v->rows&&q->cols==k->cols&&q->cols==v->cols&&heads>0&&q->cols%heads==0,"attention shape");
    const auto n=q->rows,d=q->cols,hsize=d/heads;const double scale=1/std::sqrt(double(hsize));
    Vec weights(heads*n*n,0), y(n*d,0);
    for(std::size_t h=0;h<heads;++h)for(std::size_t i=0;i<n;++i){
        const auto base=(h*n+i)*n;double mx=-std::numeric_limits<double>::infinity(),sum=0;
        for(std::size_t j=0;j<=i;++j){double z=0;for(std::size_t c=h*hsize;c<(h+1)*hsize;++c)z+=q->v[idx(i,c,d)]*k->v[idx(j,c,d)];weights[base+j]=z*scale;mx=std::max(mx,z*scale);}
        for(std::size_t j=0;j<=i;++j){weights[base+j]=std::exp(weights[base+j]-mx);sum+=weights[base+j];}
        for(std::size_t j=0;j<=i;++j){const double p=weights[base+j]/sum;weights[base+j]=p;
            for(std::size_t c=h*hsize;c<(h+1)*hsize;++c)y[idx(i,c,d)]+=p*v->v[idx(j,c,d)];}}
    auto*o=t.make(n,d,std::move(y));o->propagate=[=,w=std::move(weights)]{
        Vec da(n);
        for(std::size_t h=0;h<heads;++h)for(std::size_t i=0;i<n;++i){const auto base=(h*n+i)*n;double avg=0;
            for(std::size_t j=0;j<=i;++j){double z=0;for(std::size_t c=h*hsize;c<(h+1)*hsize;++c){
                double g=o->g[idx(i,c,d)];z+=g*v->v[idx(j,c,d)];v->g[idx(j,c,d)]+=w[base+j]*g;}da[j]=z;avg+=w[base+j]*z;}
            for(std::size_t j=0;j<=i;++j){double ds=w[base+j]*(da[j]-avg)*scale;
                for(std::size_t c=h*hsize;c<(h+1)*hsize;++c){q->g[idx(i,c,d)]+=ds*k->v[idx(j,c,d)];k->g[idx(j,c,d)]+=ds*q->v[idx(i,c,d)];}}}
    };return o;
}
Node* cross_entropy(Tape&t,Node*x,std::size_t row,int target){
    require(row<x->rows&&target>=0&&std::size_t(target)<x->cols,"cross entropy target");
    const auto d=x->cols,base=row*d;double mx=*std::max_element(x->v.begin()+base,x->v.begin()+base+d),sum=0;Vec p(d);
    for(std::size_t j=0;j<d;++j){p[j]=std::exp(x->v[base+j]-mx);sum+=p[j];}
    for(auto& v:p)v/=sum;
    const double loss=mx+std::log(sum)-x->v[base+std::size_t(target)];
    auto*o=t.make(1,1,{loss});o->propagate=[=,p=std::move(p)]{for(std::size_t j=0;j<d;++j)x->g[base+j]+=o->g[0]*(p[j]-(j==std::size_t(target)?1.0:0.0));};return o;
}
void Config::validate()const{
    require(vocab==13&&context>=9&&context<=64&&dim>=4&&dim<=128&&heads>=1&&heads<=8&&dim%heads==0&&hidden>=4&&hidden<=512&&layers>=1&&layers<=4,"invalid config");
}
Model::Model(Config cfg,std::uint64_t seed):cfg_(cfg){
    cfg_.validate();std::mt19937_64 rng(seed);const auto D=cfg_.dim,F=cfg_.hidden;
    auto make=[&](std::string name,std::size_t r,std::size_t c,double stddev,double constant=0){
        Param p{std::move(name),r,c,Vec(r*c,constant),Vec(r*c,0),Vec(r*c,0),Vec(r*c,0)};
        if(stddev>0){std::normal_distribution<double> dis(0,stddev);for(auto& x:p.value)x=dis(rng);}
        params_.push_back(std::move(p));};
    make("token_embedding",cfg_.vocab,D,.10);make("position_embedding",cfg_.context,D,.10);
    for(std::size_t i=0;i<cfg_.layers;++i){
        std::string pre="block"+std::to_string(i)+".";
        make(pre+"ln1_gamma",1,D,0,1);make(pre+"ln1_beta",1,D,0);
        for(const char* w:{"query","key","value","out"})make(pre+w,D,D,std::sqrt(1.0/D));
        make(pre+"ln2_gamma",1,D,0,1);make(pre+"ln2_beta",1,D,0);
        make(pre+"ff_in",D,F,std::sqrt(1.0/D));make(pre+"ff_bias",1,F,0);
        make(pre+"ff_out",F,D,std::sqrt(1.0/F));make(pre+"out_bias",1,D,0);
    }
    make("final_gamma",1,D,0,1);make("final_beta",1,D,0);
    make("lm_head",D,cfg_.vocab,std::sqrt(1.0/D));make("lm_bias",1,cfg_.vocab,0);
}
Node* Model::forward(Tape&t,const std::vector<int>& ids,std::vector<Node*>&p)const{
    require(!ids.empty()&&ids.size()<=cfg_.context,"invalid context length");p.clear();
    for(const auto& w:params_)p.push_back(t.make(w.rows,w.cols,w.value));
    auto*x=embed(t,p[0],p[1],ids);std::size_t j=2;
    for(std::size_t i=0;i<cfg_.layers;++i){
        auto*a=layernorm(t,x,p[j],p[j+1]);auto*q=matmul(t,a,p[j+2]);auto*k=matmul(t,a,p[j+3]);auto*v=matmul(t,a,p[j+4]);
        x=add(t,x,matmul(t,causal_attention(t,q,k,v,cfg_.heads),p[j+5]));
        auto*b=layernorm(t,x,p[j+6],p[j+7]);auto*f=gelu(t,bias(t,matmul(t,b,p[j+8]),p[j+9]));
        x=add(t,x,bias(t,matmul(t,f,p[j+10]),p[j+11]));j+=12;
    }
    return bias(t,matmul(t,layernorm(t,x,p[j],p[j+1]),p[j+2]),p[j+3]);
}
double Model::loss(const std::vector<int>& ids,int target,bool back){
    Tape t;std::vector<Node*> p;auto*logits=forward(t,ids,p);auto*ce=cross_entropy(t,logits,ids.size()-1,target);
    if(back){t.backward(ce);for(std::size_t i=0;i<p.size();++i)for(std::size_t j=0;j<p[i]->g.size();++j)params_[i].grad[j]+=p[i]->g[j];}
    return ce->v[0];
}
Vec Model::logits(const std::vector<int>& ids){Tape t;std::vector<Node*>p;auto*o=forward(t,ids,p);return Vec(o->v.end()-o->cols,o->v.end());}
void Model::zero_grad(){for(auto& p:params_)std::fill(p.grad.begin(),p.grad.end(),0);}
void Model::update(double lr,std::size_t batch,double clip){
    require(batch>0&&std::isfinite(lr)&&lr>0&&lr<=1&&std::isfinite(clip)&&clip>0,"invalid update");
    double gnorm=0;for(const auto& p:params_)for(double x:p.grad){require(std::isfinite(x),"nonfinite gradient");gnorm+=std::pow(x/double(batch),2);}
    double sc=std::min(1.0,clip/(std::sqrt(gnorm)+1e-30))/double(batch);++step_;
    constexpr double b1=.9,b2=.999;const double c1=1-std::pow(b1,double(step_)),c2=1-std::pow(b2,double(step_));
    for(auto& p:params_)for(std::size_t j=0;j<p.value.size();++j){const double g=p.grad[j]*sc;p.m[j]=b1*p.m[j]+(1-b1)*g;p.v[j]=b2*p.v[j]+(1-b2)*g*g;
        p.value[j]-=lr*(p.m[j]/c1)/(std::sqrt(p.v[j]/c2)+1e-8);require(std::isfinite(p.value[j]),"nonfinite parameter");}
    zero_grad();
}
int Model::predict(const std::vector<int>& ids){auto p=logits(ids);return int(std::max_element(p.begin(),p.end())-p.begin());}
int Model::sample(const std::vector<int>&ids,double temp,std::size_t top_k,std::mt19937_64&rng){
    require(std::isfinite(temp)&&temp>=0&&top_k<=cfg_.vocab,"invalid sampling settings");if(temp==0)return predict(ids);auto l=logits(ids);
    std::vector<int> ix(l.size());std::iota(ix.begin(),ix.end(),0);std::stable_sort(ix.begin(),ix.end(),[&](int a,int b){return l[a]>l[b];});if(top_k&&top_k<ix.size())ix.resize(top_k);
    Vec w;for(int i:ix)w.push_back(std::exp((l[i]-l[ix[0]])/temp));std::discrete_distribution<std::size_t> pick(w.begin(),w.end());return ix[pick(rng)];
}
void Model::save(const std::string&path)const{
    std::ofstream f(path);if(!f)throw std::runtime_error("cannot write checkpoint");
    f<<"TENSORFORGE_CHECKPOINT_1\n"<<cfg_.vocab<<' '<<cfg_.context<<' '<<cfg_.dim<<' '<<cfg_.heads<<' '<<cfg_.hidden<<' '<<cfg_.layers<<' '<<step_<<'\n'<<params_.size()<<'\n';
    f<<std::setprecision(17);
    for(const auto& p:params_){f<<p.name<<' '<<p.rows<<' '<<p.cols<<'\n';for(const Vec* row:{&p.value,&p.m,&p.v}){for(double x:*row)f<<x<<' ';f<<'\n';}}
    if(!f)throw std::runtime_error("checkpoint write failed");
}
Model Model::load(const std::string&path){
    std::ifstream f(path);std::string magic;if(!(f>>magic)||magic!="TENSORFORGE_CHECKPOINT_1")throw std::runtime_error("invalid checkpoint header");Config c;std::uint64_t step;
    if(!(f>>c.vocab>>c.context>>c.dim>>c.heads>>c.hidden>>c.layers>>step)||step>1000000000ULL)throw std::runtime_error("invalid checkpoint config");
    Model m(c,0);m.step_=step;std::size_t n;
    if(!(f>>n)||n!=m.params_.size())throw std::runtime_error("checkpoint parameter count mismatch");
    for(auto& p:m.params_){std::string name;std::size_t r,cols;if(!(f>>name>>r>>cols)||name!=p.name||r!=p.rows||cols!=p.cols)throw std::runtime_error("checkpoint shape/name mismatch");
        for(Vec* row:{&p.value,&p.m,&p.v})for(double& x:*row)if(!(f>>x)||!std::isfinite(x)||(row==&p.v&&x<0))throw std::runtime_error("invalid checkpoint value");}
    std::string extra;if(f>>extra)throw std::runtime_error("trailing checkpoint data");return m;
}
static const std::vector<std::string> vocab={"BOS","S0","S1","S2","ASK","V0","V1","V2","V3","V4","V5","V6","V7"};
std::string token_name(int id){require(id>=0&&std::size_t(id)<vocab.size(),"invalid token");return vocab[std::size_t(id)];}
int token_id(const std::string&s){auto it=std::find(vocab.begin(),vocab.end(),s);require(it!=vocab.end(),"unknown token");return int(it-vocab.begin());}
std::vector<int> tokenize(const std::string&s){require(s.size()<=1024,"prefix text too long");std::istringstream stream(s);std::vector<int> ids;std::string item;while(stream>>item)ids.push_back(token_id(item));return ids;}
Dataset dataset(std::uint64_t seed){
    // All 512 value triples; split whole triples to prevent any query variant crossing train/test.
    std::vector<int> triples(512);std::iota(triples.begin(),triples.end(),0);std::mt19937_64 rng(seed);std::shuffle(triples.begin(),triples.end(),rng);Dataset d;
    for(std::size_t i=0;i<triples.size();++i){int j=triples[i],a=5+j/64,b=5+(j/8)%8,c=5+j%8;auto& out=i<410?d.train:d.test;
        for(int q=1;q<=3;++q)out.push_back({{0,1,a,2,b,3,c,4,q},q==1?a:q==2?b:c});}
    return d;
}
Metrics evaluate(Model&m,const std::vector<Example>& data){
    Metrics z;z.n=data.size();if(!z.n)return z;
    for(const auto&e:data){auto l=m.logits(e.prefix);double mx=*std::max_element(l.begin(),l.end()),sum=0;for(double x:l)sum+=std::exp(x-mx);
        z.loss+=mx+std::log(sum)-l[std::size_t(e.target)];z.accuracy+=int(std::max_element(l.begin(),l.end())-l.begin())==e.target;}
    z.loss/=double(z.n);z.accuracy/=double(z.n);return z;
}
Check gradient_check(Model&m,const Example&e,std::uint64_t seed,std::size_t per){
    require(per>=1&&per<=100,"gradient count");m.zero_grad();m.loss(e.prefix,e.target,true);std::mt19937_64 rng(seed);Check c;constexpr double eps=1e-5;
    for(auto& p:m.parameters()){
        // Choose largest-magnitude gradient and seeded extra indices; ensures nonzero embedding paths are checked.
        std::vector<std::size_t> ix;auto best=std::max_element(p.grad.begin(),p.grad.end(),[](double a,double b){return std::abs(a)<std::abs(b);});ix.push_back(std::size_t(best-p.grad.begin()));
        std::uniform_int_distribution<std::size_t> dis(0,p.value.size()-1);for(std::size_t i=1;i<per;++i)ix.push_back(dis(rng));
        for(auto k:ix){double x=p.value[k],g=p.grad[k];p.value[k]=x+eps;double a=m.loss(e.prefix,e.target);p.value[k]=x-eps;double b=m.loss(e.prefix,e.target);p.value[k]=x;
            double n=(a-b)/(2*eps),error=std::abs(n-g);c.max_absolute=std::max(c.max_absolute,error);
            c.max_relative=std::max(c.max_relative,error/std::max(1e-4,std::abs(n)+std::abs(g)));++c.count;}
    }
    m.zero_grad();return c;
}
}
