// D2Q9: src/wind_tunnel.py ile aynı taşıma, sınırlar, çarpışma ve momentum hesabı.
// Izgara ve dağılımlar gerçek zamanlı olarak tarayıcıda hesaplanır.
class WindTunnel {
  constructor(mask, nx = 260, ny = 120, speed = .065, tau = .56, ground = 2) {
    this.nx = nx; this.ny = ny; this.n = nx * ny;
    this.u = speed; this.tau = tau; this.ground = ground;
    this.cx = [0,0,1,1,1,0,-1,-1,-1];
    this.cy = [0,1,1,0,-1,-1,-1,0,1];
    this.w = Float32Array.from([4/9,1/9,1/36,1/9,1/36,1/9,1/36,1/9,1/36]);
    this.opp = [0,5,6,7,8,1,2,3,4];
    this.car = Uint8Array.from(mask); this.solid = Uint8Array.from(mask);
    this.solid.fill(1, (ny-ground)*nx);
    let min=ny, max=-1;
    for(let p=0;p<this.n;p++) if(this.car[p]) {let y=Math.floor(p/nx);min=Math.min(min,y);max=Math.max(max,y);}
    this.h=max-min+1;
    if(this.h<=0) throw Error("Araç maskesi boş.");
    this.neighbors = this.cx.map((cx,i)=>{
      const cy=this.cy[i], m=new Int32Array(this.n);
      for(let y=0;y<ny;y++) for(let x=0;x<nx;x++)
        m[y*nx+x]=((y-cy+ny)%ny)*nx+(x-cx+nx)%nx;
      return m;
    });
    this.links = this.cx.map((cx,i)=>{
      const list=[]; if(cx) for(let p=0;p<this.n;p++) if(this.car[p] && !this.solid[this.neighbors[i][p]]) list.push(p);
      return list;
    });
    this.reset();
  }
  reset(){
    this.f=Array.from({length:9},()=>new Float32Array(this.n));
    this.tmp=Array.from({length:9},()=>new Float32Array(this.n));
    this.ux=new Float32Array(this.n);this.uy=new Float32Array(this.n);this.rho=new Float32Array(this.n).fill(1);
    this.fx=0;this.steps=0;this.cdSum=0;this.cdCount=0;
    for(let p=0;p<this.n;p++){
      const u=this.solid[p]?0:this.u; this.ux[p]=u;
      for(let i=0;i<9;i++){const q=this.cx[i]*u;this.f[i][p]=this.w[i]*(1+3*q+4.5*q*q-1.5*u*u);}
    }
  }
  step(count=1){
    const {nx,ny,n,w,cx,cy,opp,neighbors,links,solid,tau}=this;
    const f=this.f,g=this.tmp, ux=this.ux,uy=this.uy,rho=this.rho;
    for(let k=0;k<count;k++){
      // numpy.roll, ardından aynı sınırların üzerine yazılması
      for(let i=0;i<9;i++){
        const a=f[i],b=g[i],m=neighbors[i];
        for(let p=0;p<n;p++) b[p]=a[m[p]];
      }
      for(let x=0;x<nx;x++){
        g[1][x]=f[5][x];g[2][x]=f[4][x];g[8][x]=f[6][x];
        for(let i=0;i<9;i++) g[i][(ny-1)*nx+x]=w[i];
      }
      for(let i=0;i<9;i++){
        const q=cx[i]*this.u, inlet=w[i]*(1+3*q+4.5*q*q-1.5*this.u*this.u);
        for(let y=0;y<ny;y++){const p=y*nx;g[i][p+nx-1]=g[i][p+nx-2];g[i][p]=inlet;}
      }
      let fx=0;
      for(let i=0;i<9;i++){let total=0;for(const p of links[i])total+=g[i][p];fx+=2*cx[i]*total;}
      this.fx=fx;
      for(let p=0;p<n;p++){
        let r=g[0][p]+g[1][p]+g[2][p]+g[3][p]+g[4][p]+g[5][p]+g[6][p]+g[7][p]+g[8][p];
        if(!Number.isFinite(r)||r<=0)throw Error("Akış kararsızlaştı. Tüneli sıfırlayın.");
        rho[p]=r;
        if(solid[p]){
          ux[p]=0;uy[p]=0;for(let i=0;i<9;i++)f[i][p]=g[opp[i]][p];continue;
        }
        let x=(g[2][p]+g[3][p]+g[4][p]-g[6][p]-g[7][p]-g[8][p])/r;
        let y=(g[1][p]+g[2][p]+g[8][p]-g[4][p]-g[5][p]-g[6][p])/r;
        if(p%nx===0){x=this.u;y=0;r=1;rho[p]=r;}
        ux[p]=x;uy[p]=y;const s=x*x+y*y;
        for(let i=0;i<9;i++){
          const q=cx[i]*x+cy[i]*y,eq=w[i]*r*(1+3*q+4.5*q*q-1.5*s);
          f[i][p]=g[i][p]-(g[i][p]-eq)/tau;
        }
      }
      this.steps++;
      if(this.steps>4500){this.cdSum+=this.cd();this.cdCount++;}
    }
  }
  cd(){return this.fx/(.5*this.u*this.u*this.h);}
  vorticity(p){
    const x=p%this.nx,y=Math.floor(p/this.nx);
    const left=x>0?p-1:p,right=x<this.nx-1?p+1:p;
    const up=y>0?p-this.nx:p,down=y<this.ny-1?p+this.nx:p;
    return (this.uy[right]-this.uy[left])/(left===p||right===p?1:2)-(this.ux[down]-this.ux[up])/(up===p||down===p?1:2);
  }
}
function maskFromRuns(runs,n) {
  const mask=new Uint8Array(n);
  for(let i=0;i<runs.length;i+=2)mask.fill(1,runs[i],runs[i+1]);
  return mask;
}
if(typeof module!=="undefined")module.exports={WindTunnel,maskFromRuns};
