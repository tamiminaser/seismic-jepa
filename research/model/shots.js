// Geometry and shot splits are fixed before fitting. No test field enters training.
const preset=require('./presets');
function designs(set){
  const specs={
    train:[
      [127,60,93,120,17,27,14,11,'vertical'],
      [172,115,42,67,16,14,19,14,'x'],
      [0,105,66,98,30,28,17,16,'explosion'],
      [110,0,80,146,14,22,16,13,'y'],
      [175,103,86,73,25,16,11,15,'vertical'],
      [0,27,104,88,20,30,14,17,'x'],
      [145,51,61,158,19,27,15,12,'explosion'],
      [60,111,81,119,33,15,13,11,'x'],
      [0,142,18,55,15,25,12,14,'vertical'],
      [165,39,106,104,14,31,17,17,'explosion'],
      [0,0,98,115,25,32,18,13,'y'],
      [98,86,39,83,22,21,12,12,'vertical']
    ],
    validation:[
      [119,89,82,109,16,19,15,12,'vertical'],
      [0,98,56,82,26,30,13,15,'x'],
      [164,27,92,127,23,20,17,15,'explosion']
    ],
    blind:[
      [182,122,96,61,31,23,13,13,'vertical'],
      [75,24,112,130,14,30,20,11,'y'],
      [0,131,60,92,17,19,16,14,'explosion']
    ]
  };
  return specs[set].map(([width,throwM,relief,channelWidth,sx,sy,sz,freq,source])=>Object.assign(preset('basin'),{width,throwM,relief,channelWidth,sx,sy,sz,freq,source}));
}
module.exports=designs;
