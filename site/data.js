/* The models of Mference 0.4. disk is the download in GB, from Mference/README.md.
   minRam is the memory the app asks for (EngineProductSlot.minimumPhysicalMemory);
   below it the app does not offer the model. short and blurb are site copy. */
window.MF = (function(){
  var FAMS=[
    {id:"gemma",short:"Gemma 4 12B",tiny:"Gemma",blurb:"Your everyday model for chat, mail, files and images",disk:7.5,minRam:16},
    {id:"minicpm15b",short:"MiniCPM5 15B",tiny:"MiniCPM5",blurb:"An alternative for chat and other text tasks",disk:9.78,minRam:16},
    {id:"swiftqwen4",short:"Swift-Qwen4 35B",tiny:"Qwen4",blurb:"A larger model for research, planning and complex text",disk:25.54,minRam:32}
  ];
  function fits(f,ram){return ram>=f.minRam;}
  return {FAMS:FAMS,fits:fits};
})();
