#include <algorithm>
#include <cmath>
#include <vector>
// Sum ranks of treated cells across positive values and the implicit zero tie.
extern "C" void run(int n,int size,const int *idx,const int *tp,const double *tv,const int *cp,const double *cv,double *z){
 std::vector<std::pair<double,int>> values;
 const double N=2.*n;
 for(int j=0;j<size;++j){
  int g=idx[j],nt=tp[g+1]-tp[g],nc=cp[g+1]-cp[g],zero=2*n-nt-nc;
  double ties=(double)zero*(zero-1)*(zero+1),rank=(double)(n-nt)*(zero+1)/2;
  values.clear();
  for(int i=tp[g];i<tp[g+1];++i)values.emplace_back(tv[i],1);
  for(int i=cp[g];i<cp[g+1];++i)values.emplace_back(cv[i],0);
  std::sort(values.begin(),values.end());
  for(int i=0;i<nt+nc;){
   int a=i,t=0;double v=values[i].first;
   while(i<nt+nc && values[i].first==v)t+=values[i++].second;
   int k=i-a; rank+=t*(zero+.5*(a+i+1));ties+=(double)k*(k-1)*(k+1);
  }
  double sd=std::sqrt(n*(double)n/12*(N+1-ties/(N*(N-1))));
  z[j]=sd>0?(rank-n*(N+1)/2)/sd:0;
 }
}
