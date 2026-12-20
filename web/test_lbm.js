const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {WindTunnel,maskFromRuns}=require("./lbm.js");
const d=require("./live_data.json");
const root=path.resolve(__dirname,"..");
const r=JSON.parse(fs.readFileSync(path.join(root,"outputs/11_Ham_Sayisal_Veriler/fotograflar.json"),"utf8"));
for(const v of d.vehicles){
 const t=new WindTunnel(maskFromRuns(v.runs,d.nx*d.ny),d.nx,d.ny,d.u,d.tau,d.ground);
 t.step(6500);
 const expected=r.find(x=>x.dosya===v.key).cd2;
 const cd=t.cdSum/t.cdCount;
 console.log(v.name,cd.toFixed(5),expected.toFixed(5));
 assert.ok(Math.abs(cd-expected)<.005);
 assert.ok(t.ux.every((x,i)=>!t.solid[i]||x===0));
 t.reset();t.u=.08;t.step(100);assert.ok(Number.isFinite(t.cd()));
}
console.log("5 arac: tarayici ve Python Cd ortalamalari uyumlu.");
