#include <cmath>
#include <vector>
#include <numeric>
#include <thread>
#include <algorithm>
#include <cstdio>
#include <atomic>
using namespace std;
struct P{
 float x,y,z;
 P operator +(P o)const{return {x+o.x,y+o.y,z+o.z};}
 P operator -(P o)const{return {x-o.x,y-o.y,z-o.z};}
 P operator *(float f)const{return {x*f,y*f,z*f};}
 P operator *(P o)const{return {x*o.x,y*o.y,z*o.z};}
 float dot(P o)const{return x*o.x+y*o.y+z*o.z;}
 P cross(P o)const{return {y*o.z-z*o.y,z*o.x-x*o.z,x*o.y-y*o.x};}
 float at(int i)const{return i==0?x:i==1?y:z;}
};
P lo(P p,P q){return {min(p.x,q.x),min(p.y,q.y),min(p.z,q.z)};}
P hi(P p,P q){return {max(p.x,q.x),max(p.y,q.y),max(p.z,q.z)};}
struct Tri{P v,e,f,center;};
struct Node{
 P l,h;
 int left,right,begin,end;
 float enter(P o,P inv,float t) const{
  P a=(l-o)*inv,b=(h-o)*inv,L=lo(a,b),H=hi(a,b);
  float near=max(0.f,max(L.x,max(L.y,L.z))),far=min(t,min(H.x,min(H.y,H.z)));
  return far>=near?near:1000.f;
 }
};
vector<Tri> tris;
vector<Node> tree;
int split(int begin,int end){
 Node n={{100,100,100},{-100,-100,-100},-1,-1,begin,end};
 for(int i=begin;i<end;++i){
  auto &t=tris[i]; n.l=lo(n.l,lo(t.v,lo(t.v+t.e,t.v+t.f)));
  n.h=hi(n.h,hi(t.v,hi(t.v+t.e,t.v+t.f)));
 }
 if(end-begin>6){
  auto ext=n.h-n.l;
  int k=ext.x>ext.y&&ext.x>ext.z?0:ext.y>ext.z?1:2;
  int mid=(begin+end)/2;
  nth_element(tris.begin()+begin,tris.begin()+mid,tris.begin()+end,[=](const Tri&a,const Tri&b){return a.center.at(k)<b.center.at(k);});
  n.left=split(begin,mid);n.right=split(mid,end);
 }
 tree.push_back(n);return tree.size()-1;
}
float hit(int id,P o,P d,P inv,float t){
 auto &node=tree[id];
 if(node.left<0){
  for(int j=node.begin;j<node.end;++j){
   const auto &f=tris[j];
   P p=d.cross(f.f);float det=f.e.dot(p);if(abs(det)<1e-10f)continue;
   P s=o-f.v;float u=s.dot(p)/det;if(u<0.f||u>1.f)continue;
   P q=s.cross(f.e);float v=d.dot(q)/det;if(v<0.f||u+v>1.f)continue;
   float z=f.f.dot(q)/det;if(z>.0012f)t=min(z,t);
  }
  return t;
 }
 int a=node.left,b=node.right;
 float x=tree[a].enter(o,inv,t),y=tree[b].enter(o,inv,t);
 if(y<x){swap(a,b);swap(x,y);}
 if(x<t)t=hit(a,o,d,inv,t);
 if(y<t)t=hit(b,o,d,inv,t);
 return t;
}
int main(int argc,char**argv){
 FILE*f=fopen("model.bin","rb");
 vector<P> p,n;vector<int>group;
 for(int k=0;k<5;k++){
  int count,num;
  fread(&count,4,1,f);fread(&num,4,1,f);
  int base=p.size();p.resize(base+count);n.resize(base+count);group.resize(base+count,k);
  fread(p.data()+base,12,count,f);fread(n.data()+base,12,count,f);
  for(int i=0;i<num;i++){
   int idx[3];fread(idx,4,3,f);
   P a=p[base+idx[0]],b=p[base+idx[1]],c=p[base+idx[2]];
   tris.push_back({a,b-a,c-a,(a+b+c)*(1.f/3)});
  }
 }
 fclose(f);int root=split(0,tris.size());
 const int samples=atoi(argv[1]);
 vector<P>dirs;
 for(int j=0;j<samples;j++){
  float z=1-2*(j+.5f)/samples,a=j*2.39996323f+.037f,s=sqrt(1-z*z);
  dirs.push_back({s*cos(a),s*sin(a),z});
 }
 vector<unsigned char>output(p.size());
 atomic<int>idx{0};
 auto bake=[&](){
  for(int start;(start=idx.fetch_add(128))<(int)p.size();){
   for(int i=start;i<min(start+128,(int)p.size());i++){
    float sums[]={0,0},weights[]={0,0};
    float radius=group[i]==1?.5f:group[i]==0?.31f:.165f;
    for(P d:dirs){
     float c=n[i].dot(d);
     int side=c>0;
     float w=.12f+.88f*abs(c);
     float t=hit(root,p[i],d,{1/d.x,1/d.y,1/d.z},radius);
     float visibility=sqrt(t/radius);
     sums[side]+=visibility*w;
     weights[side]+=w;
    }
    float occ=max(sums[0]/max(weights[0],.0001f),sums[1]/max(weights[1],.0001f));
    output[i]=round(255*min(1.f,occ));
   }
  }
 };
 vector<thread>workers;
 for(int i=0;i<7;i++)workers.emplace_back(bake);
 for(auto &t:workers)t.join();
 f=fopen("ao.bin","wb");fwrite(output.data(),1,output.size(),f);fclose(f);
}
