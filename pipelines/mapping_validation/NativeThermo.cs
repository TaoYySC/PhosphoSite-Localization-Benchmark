using System;
using System.IO;
using System.Collections.Generic;
using System.Globalization;
using ThermoFisher.CommonCore.RawFileReader;
using ThermoFisher.CommonCore.Data.Business;
class NativeThermo {
 static void Main(string[] args) {
  CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
  var groups=new Dictionary<string,HashSet<int>>();
  foreach(var line in File.ReadLines(args[0])) { var f=line.Split('\t'); if(f[0]=="raw_path")continue; if(!groups.ContainsKey(f[0]))groups[f[0]]=new HashSet<int>();groups[f[0]].Add(int.Parse(f[1])); }
  using(var w=new StreamWriter(args[1])) {
   w.WriteLine("raw_path\tscan_number\tnative_id\tms_order\tretention_time_minutes\tprecursor_mz\ttrailer_charge\tmonoisotopic_mz\tfilter\tstatus");
   foreach(var g in groups) {
    int written=0;
    try {
     var raw=RawFileReaderAdapter.FileFactory(g.Key);
     try {
      raw.SelectInstrument(Device.MS,1);
      foreach(int scan in g.Value) {
       try {var fil=raw.GetFilterForScanNumber(scan);var se=raw.GetScanEventForScanNumber(scan);var trailer=raw.GetTrailerExtraInformation(scan);string charge="NR",mono="NR";
        for(int i=0;i<trailer.Labels.Length;i++){if(trailer.Labels[i].Trim().StartsWith("Charge State"))charge=trailer.Values[i];if(trailer.Labels[i].Trim().StartsWith("Monoisotopic M/Z"))mono=trailer.Values[i];}
        string pm="NR";try{pm=se.GetReaction(0).PrecursorMass.ToString("R");}catch{}
        w.WriteLine(g.Key+"\t"+scan+"\tcontrollerType=0 controllerNumber=1 scan="+scan+"\t"+fil.MSOrder+"\t"+raw.RetentionTimeFromScanNumber(scan).ToString("R")+"\t"+pm+"\t"+charge+"\t"+mono+"\t"+fil.ToString()+"\tNATIVE_RAW_API_READ");
       }catch(Exception e){w.WriteLine(g.Key+"\t"+scan+"\tNR\tNR\tNR\tNR\tNR\tNR\t\tSCAN_ERROR:"+e.Message.Replace('\t',' ').Replace('\r',' ').Replace('\n',' '));}
       written++;
      }
     } finally { try { raw.Dispose(); } catch {} }
    } catch(Exception e) {
     if(written==0) foreach(int scan in g.Value) w.WriteLine(g.Key+"\t"+scan+"\tNR\tNR\tNR\tNR\tNR\tNR\t\tRAW_ERROR:"+e.Message.Replace('\t',' ').Replace('\r',' ').Replace('\n',' '));
    }
   }
  }
 }
}
