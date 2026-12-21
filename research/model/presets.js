function preset(kind){
  const cfg={n:40,dx:16,kind:'dome',speed:2200,vs:1200,eps:.18,delta:.06,gamma:.18,
    other:2800,vsB:1500,epsB:.08,deltaB:.03,gammaB:.1,depth:.675,sx:20,sy:20,sz:15,freq:14,sigma:22,source:'vertical'};
  if(['basin','rift','arch'].includes(kind)){
    const setup=typeof module!=='undefined'&&module.exports?require('./solver').basinSetup:basinSetup;
    Object.assign(cfg,setup(kind),{kind:'basin',source:'vertical',freq:12,n:48,dx:640/48,sx:12,sy:30,sz:18});
  }
  if(kind==='channel')Object.assign(cfg,{kind:'channel',sx:12,sy:30,sz:18,n:48,dx:640/48,source:'x',freq:12});
  if(kind==='ps'||kind==='null')Object.assign(cfg,{kind:kind==='ps'?'flat':'uniform',speed:2000,vs:1000,eps:0,delta:0,gamma:0,
    other:3000,vsB:1600,epsB:0,deltaB:0,gammaB:0,depth:.625,source:'explosion',freq:18,n:48,dx:640/48,sx:24,sy:24,sz:15});
  if(kind==='sh'||kind==='sh0')Object.assign(cfg,{kind:'uniform',source:'y',sz:20,gamma:kind==='sh'?.24:0,freq:14});
  return cfg;
}
if(typeof module!=='undefined')module.exports=preset;

