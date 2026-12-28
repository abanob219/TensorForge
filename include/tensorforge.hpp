#pragma once
#include <vector>
#include <string>
#include <memory>
#include <functional>
#include <random>
#include <cstddef>
#include <cstdint>

namespace tf {
using Vec = std::vector<double>;
struct Node {
    std::size_t rows, cols;
    Vec v, g;
    std::function<void()> propagate;
    Node(std::size_t r,std::size_t c, Vec value);
};
struct Tape {
    std::vector<std::unique_ptr<Node>> nodes;
    Node* make(std::size_t r,std::size_t c, Vec v,std::function<void()> fn={});
    void backward(Node* scalar);
};
Node* matmul(Tape&, Node*, Node*);
Node* add(Tape&, Node*, Node*);
Node* bias(Tape&, Node*, Node*);
Node* embed(Tape&, Node*, Node*, const std::vector<int>&);
Node* layernorm(Tape&, Node*, Node*, Node*);
Node* gelu(Tape&, Node*);
Node* causal_attention(Tape&, Node*, Node*, Node*, std::size_t heads);
Node* cross_entropy(Tape&, Node*, std::size_t row, int target);

struct Config {
    std::size_t vocab=13, context=9, dim=24, heads=3, hidden=48, layers=1;
    void validate() const;
};
struct Param {
    std::string name;
    std::size_t rows,cols;
    Vec value,grad,m,v;
};
class Model {
    Config cfg_;
    std::vector<Param> params_;
    std::uint64_t step_=0;
public:
    explicit Model(Config cfg=Config{},std::uint64_t seed=42);
    const Config& config() const {return cfg_;}
    std::vector<Param>& parameters() {return params_;}
    const std::vector<Param>& parameters() const {return params_;}
    std::uint64_t steps() const {return step_;}
    Node* forward(Tape&, const std::vector<int>&, std::vector<Node*>& leaves) const;
    double loss(const std::vector<int>&,int target,bool backward=false);
    Vec logits(const std::vector<int>&);
    void zero_grad();
    void update(double lr,std::size_t batch,double clip=1.0);
    int predict(const std::vector<int>&);
    int sample(const std::vector<int>&,double temperature,std::size_t top_k,std::mt19937_64&);
    void save(const std::string&) const;
    static Model load(const std::string&);
};
struct Example {std::vector<int> prefix; int target;};
struct Dataset {std::vector<Example> train,test;};
Dataset dataset(std::uint64_t seed=42);
std::string token_name(int);
int token_id(const std::string&);
std::vector<int> tokenize(const std::string&);
struct Metrics {double loss=0,accuracy=0;std::size_t n=0;};
Metrics evaluate(Model&,const std::vector<Example>&);
struct Check {double max_relative=0,max_absolute=0;std::size_t count=0;};
Check gradient_check(Model&,const Example&,std::uint64_t seed=9,std::size_t per_param=3);
}
