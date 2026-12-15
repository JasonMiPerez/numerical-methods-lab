// Educational refactor of Jason M. Perez's Gaussian-Elimination.cpp.
// Pivoted RREF; augmented-row input; explicit ranks, free variables, and traces.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using Matrix = std::vector<std::vector<double>>;

static void print_matrix(const Matrix& a) {
    for(const auto& row:a) { for(double x:row) std::cout<<x<<' '; std::cout<<'\n'; }
}

int main(int argc,char** argv) {
    bool trace=false;
    for(int i=1;i<argc;++i) {
        if(std::string(argv[i])=="--trace") trace=true;
        else if(std::string(argv[i])=="--help") {
            std::cout<<"Input: m n, then m augmented rows of n coefficients and one RHS. Optional --trace.\n";
            return 0;
        } else { std::cerr<<"Unknown argument\n"; return 2; }
    }
    int m=0,n=0;
    if(!(std::cin>>m>>n)||m<1||n<1||m>1000||n>1000) {
        std::cerr<<"Dimensions must be integers from 1 to 1000\n"; return 2;
    }
    Matrix a(m,std::vector<double>(n+1));
    for(auto& row:a) for(double& x:row) if(!(std::cin>>x)||!std::isfinite(x)) {
        std::cerr<<"Expected finite entries in augmented-row order\n"; return 2;
    }
    // Normalize each input equation to limit sensitivity to simple row scaling.
    for(auto& row:a) {
        double scale=0; for(int j=0;j<n;++j) scale=std::max(scale,std::abs(row[j]));
        if(scale>0) for(double& x:row) x/=scale;
    }
    constexpr double tol=1e-10;
    std::cout<<std::setprecision(12);
    if(trace) { std::cout<<"Scaled input:\n"; print_matrix(a); }
    std::vector<int> pivots;
    int r=0;
    for(int col=0;col<n&&r<m;++col) {
        int p=r;
        for(int i=r+1;i<m;++i) if(std::abs(a[i][col])>std::abs(a[p][col])) p=i;
        if(std::abs(a[p][col])<=tol) continue;
        if(p!=r) { std::swap(a[p],a[r]); if(trace) std::cout<<"swap R"<<r+1<<" R"<<p+1<<'\n'; }
        double pivot=a[r][col];
        for(double& x:a[r]) x/=pivot;
        if(trace) std::cout<<"scale R"<<r+1<<" by "<<1/pivot<<'\n';
        for(int i=0;i<m;++i) if(i!=r) {
            double multiple=a[i][col];
            if(multiple!=0) {
                for(int j=0;j<=n;++j) a[i][j]-=multiple*a[r][j];
                a[i][col]=0;
                if(trace) std::cout<<"R"<<i+1<<" -= "<<multiple<<" R"<<r+1<<'\n';
            }
        }
        pivots.push_back(col); ++r;
        if(trace) print_matrix(a);
    }
    bool inconsistent=false;
    for(const auto& row:a) {
        bool zero=true;
        for(int j=0;j<n;++j) zero=zero&&std::abs(row[j])<=tol;
        if(zero&&std::abs(row[n])>tol) inconsistent=true;
    }
    for(const auto& row:a) for(double x:row) if(!std::isfinite(x)) {
        std::cerr<<"Arithmetic overflow; rescale the input\n"; return 3;
    }
    std::cout<<"rank(A) = "<<r<<"\nrank([A|b]) = "<<r+(inconsistent?1:0)<<'\n';
    if(inconsistent) { std::cout<<"No solution\n"; return 0; }
    std::cout<<(r==n?"Unique solution\n":"Infinitely many solutions\n");
    std::vector<int> free;
    for(int col=0;col<n;++col) if(std::find(pivots.begin(),pivots.end(),col)==pivots.end()) free.push_back(col);
    for(int col:free) std::cout<<"x"<<col+1<<" = t"<<col+1<<'\n';
    for(int row=0;row<r;++row) {
        double rhs=std::abs(a[row][n])<=tol?0:a[row][n];
        std::cout<<"x"<<pivots[row]+1<<" = "<<rhs;
        for(int col:free) if(std::abs(a[row][col])>tol)
            std::cout<<" + ("<<-a[row][col]<<")*t"<<col+1;
        std::cout<<'\n';
    }
}
