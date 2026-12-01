/*
 * sim3_telemetry_capture.cc
 *
 * ns-3 simulation for one 15-second capture window of the AirCopBench
 * Sim3 subset (EmbodiedCity simulator, 3 observer UAVs).
 *
 * -----------------------------------------------------------------
 * NETWORK MODEL
 * -----------------------------------------------------------------
 * The three observer UAVs (UAV1/2/3) are SNaaS providers.
 * Each UAV serves its own cluster of ground end-devices in a disc
 * footprint below it.  This is purely UAV-to-ground: no inter-UAV
 * communication is modelled here.
 *
 * UAV0 is the moving target drone being imaged by the observers.
 * It is NOT a network participant and does NOT appear in ns-3.
 *
 * -----------------------------------------------------------------
 * PARAMETER PROVENANCE
 * -----------------------------------------------------------------
 * From official EmbodiedCity scenario YAML files (exact, no assumption):
 *   uavNX, uavNY : horizontal offset from scene centre (m)
 *   uavNZ        : altitude above ground (m)
 *   scene_001–006: altitude = 15 m; scene_002: altitude = 16 m
 *
 * From AirCopBench description CSV (parse_scene_descriptions.py):
 *   uavNDevices  : ground device count visible in UAV N's image
 *
 * Matched to the companion ICWS/SNaaS paper:
 *   carrierFrequencyHz = 3.3e9   (AERPAW A2G band)
 *   txPowerDbm         = 20.0    (Pt in the paper)
 *   dataPacketSize     = 1024 B  (1 kB data packet)
 *   simDuration        = 15.0 s
 *
 * STATED ASSUMPTIONS (no source exists; disclose in the paper):
 *   cameraHalfFovDeg = 35.0 deg  (determines ground footprint radius)
 *   deviceDataRate   = "64kbps"  (typical IoT uplink; no published value)
 *
 * -----------------------------------------------------------------
 * USAGE (place this file in ns-3-dev/scratch/)
 * -----------------------------------------------------------------
 *   ./ns3 run "sim3_telemetry_capture \
 *       --outPrefix=scene_001 \
 *       --uav1X=0.0  --uav1Y=5.2  --uav1Z=15.0 --uav1Devices=8 \
 *       --uav2X=-3.0 --uav2Y=-2.6 --uav2Z=15.0 --uav2Devices=5 \
 *       --uav3X=3.0  --uav3Y=-2.6 --uav3Z=15.0 --uav3Devices=5"
 *
 * Output: <outPrefix>_sim3_telemetry.csv  (one row per scene)
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/netanim-module.h"
#include "ns3/network-module.h"
#include "ns3/wifi-module.h"

#include <cmath>
#include <fstream>
#include <map>
#include <string>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("Sim3TelemetryCapture");

/* ------------------------------------------------------------------ */
struct Agg
{
  double rxBytes   = 0.0;
  double rxPackets = 0.0;
  double delaySum  = 0.0;
  double lostPkts  = 0.0;
  double txPackets = 0.0;
  uint32_t flows   = 0;
};

static void AccumulateFlow (Agg &a, const FlowMonitor::FlowStats &fs)
{
  a.rxBytes   += fs.rxBytes;
  a.rxPackets += fs.rxPackets;
  a.delaySum  += fs.delaySum.GetSeconds ();
  a.lostPkts  += fs.lostPackets;
  a.txPackets += fs.txPackets;
  a.flows     += 1;
}

static double ThroughputKbps (const Agg &a, double dur)
{ return (a.rxBytes * 8.0 / 1000.0) / dur; }

/* Mean end-to-end packet delay: divide by received packets, not flows. */
static double AvgDelayMs (const Agg &a)
{ return a.rxPackets > 0.0 ? (a.delaySum / a.rxPackets) * 1000.0 : 0.0; }

static double LossRate (const Agg &a)
{ return a.txPackets > 0.0 ? a.lostPkts / a.txPackets : 0.0; }

static double AvgSlantDistM (Ptr<Node> uav, const NodeContainer &devs)
{
  if (devs.GetN () == 0) return 0.0;
  Vector pu = uav->GetObject<MobilityModel> ()->GetPosition ();
  double sum = 0.0;
  for (uint32_t i = 0; i < devs.GetN (); ++i)
    {
      Vector pd = devs.Get (i)->GetObject<MobilityModel> ()->GetPosition ();
      sum += CalculateDistance (pu, pd);
    }
  return sum / static_cast<double> (devs.GetN ());
}

static double ParseToKbps (const std::string &s)
{
  double v = std::stod (s);
  if (s.find ("Gbps") != std::string::npos) return v * 1e6;
  if (s.find ("Mbps") != std::string::npos) return v * 1e3;
  if (s.find ("bps")  != std::string::npos &&
      s.find ("kbps") == std::string::npos &&
      s.find ("Kbps") == std::string::npos) return v / 1e3;
  return v;
}

/* ------------------------------------------------------------------ */
int
main (int argc, char *argv[])
{
  /* ---------- exact positions from YAML (no assumptions) ----------- */
  double uav1X = 0.0,  uav1Y = 5.2,  uav1Z = 15.0;
  double uav2X =-3.0,  uav2Y =-2.6,  uav2Z = 15.0;
  double uav3X = 3.0,  uav3Y =-2.6,  uav3Z = 15.0;

  /* ---------- device counts from description CSV ------------------- */
  uint32_t uav1Devices = 0;
  uint32_t uav2Devices = 0;
  uint32_t uav3Devices = 0;

  /* ---------- ICWS-matched parameters ----------------------------- */
  double      carrierFrequencyHz = 3.3e9;
  double      txPowerDbm         = 20.0;
  uint32_t    dataPacketSize     = 1024;
  std::string deviceDataRate     = "64kbps";

  /* ---------- assumption ------------------------------------------ */
  double cameraHalfFovDeg = 35.0;

  /* ---------- run control ----------------------------------------- */
  std::string outPrefix   = "scene_000";
  double      simDuration = 15.0;
  uint32_t    rngSeed     = 1;
  bool        enableAnim  = false;

  CommandLine cmd;
  cmd.AddValue ("uav1X",            "UAV1 X (m) from YAML",    uav1X);
  cmd.AddValue ("uav1Y",            "UAV1 Y (m) from YAML",    uav1Y);
  cmd.AddValue ("uav1Z",            "UAV1 altitude (m) from YAML", uav1Z);
  cmd.AddValue ("uav2X",            "UAV2 X (m) from YAML",    uav2X);
  cmd.AddValue ("uav2Y",            "UAV2 Y (m) from YAML",    uav2Y);
  cmd.AddValue ("uav2Z",            "UAV2 altitude (m) from YAML", uav2Z);
  cmd.AddValue ("uav3X",            "UAV3 X (m) from YAML",    uav3X);
  cmd.AddValue ("uav3Y",            "UAV3 Y (m) from YAML",    uav3Y);
  cmd.AddValue ("uav3Z",            "UAV3 altitude (m) from YAML", uav3Z);
  cmd.AddValue ("uav1Devices",      "Ground devices served by UAV1", uav1Devices);
  cmd.AddValue ("uav2Devices",      "Ground devices served by UAV2", uav2Devices);
  cmd.AddValue ("uav3Devices",      "Ground devices served by UAV3", uav3Devices);
  cmd.AddValue ("carrierFrequencyHz","Carrier frequency (Hz)",   carrierFrequencyHz);
  cmd.AddValue ("txPowerDbm",       "Tx power (dBm)",            txPowerDbm);
  cmd.AddValue ("dataPacketSize",   "Per-device payload (B)",    dataPacketSize);
  cmd.AddValue ("deviceDataRate",   "Per-device CBR rate [assumption]", deviceDataRate);
  cmd.AddValue ("cameraHalfFovDeg", "Camera half-FOV for footprint [assumption]",
                                    cameraHalfFovDeg);
  cmd.AddValue ("outPrefix",        "Output file prefix",        outPrefix);
  cmd.AddValue ("simDuration",      "Simulation duration (s)",   simDuration);
  cmd.AddValue ("rngSeed",          "RNG seed",                  rngSeed);
  cmd.AddValue ("enableAnim",       "Write NetAnim XML",         enableAnim);
  cmd.Parse (argc, argv);

  RngSeedManager::SetSeed (rngSeed);

  /* ---------------------------------------------------------------- */
  /* Nodes: 3 UAVs + their respective ground-device clusters.         */
  /* UAVs are network providers (SNaaS).                              */
  /* Devices are ground IoT/pedestrian endpoints.                     */
  /* ---------------------------------------------------------------- */
  NodeContainer uavNodes;
  uavNodes.Create (3);                              // indices 0,1,2 = UAV1,UAV2,UAV3
  Ptr<Node> nUAV1 = uavNodes.Get (0);
  Ptr<Node> nUAV2 = uavNodes.Get (1);
  Ptr<Node> nUAV3 = uavNodes.Get (2);

  NodeContainer devs1, devs2, devs3;
  devs1.Create (uav1Devices);
  devs2.Create (uav2Devices);
  devs3.Create (uav3Devices);

  NodeContainer all;
  all.Add (uavNodes);
  all.Add (devs1);
  all.Add (devs2);
  all.Add (devs3);

  /* ---------------------------------------------------------------- */
  /* Mobility                                                          */
  /* UAVs: exact positions from YAML (altitude = Z, above ground).    */
  /* Devices: uniform disc on the ground (Z=0) with radius            */
  /*   r = altitude × tan(halfFOV).                                   */
  /* ---------------------------------------------------------------- */
  {
    Ptr<ListPositionAllocator> uavAlloc = CreateObject<ListPositionAllocator> ();
    uavAlloc->Add (Vector (uav1X, uav1Y, uav1Z));
    uavAlloc->Add (Vector (uav2X, uav2Y, uav2Z));
    uavAlloc->Add (Vector (uav3X, uav3Y, uav3Z));
    MobilityHelper m;
    m.SetPositionAllocator (uavAlloc);
    m.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
    m.Install (uavNodes);
  }

  auto PlaceDevices = [&] (NodeContainer &devs, double cx, double cy, double alt)
    {
      if (devs.GetN () == 0) return;
      double r = alt * std::tan (cameraHalfFovDeg * M_PI / 180.0);
      MobilityHelper m;
      m.SetPositionAllocator ("ns3::UniformDiscPositionAllocator",
                               "rho", DoubleValue (r),
                               "X",   DoubleValue (cx),
                               "Y",   DoubleValue (cy),
                               "Z",   DoubleValue (0.0));
      m.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
      m.Install (devs);
    };

  PlaceDevices (devs1, uav1X, uav1Y, uav1Z);
  PlaceDevices (devs2, uav2X, uav2Y, uav2Z);
  PlaceDevices (devs3, uav3X, uav3Y, uav3Z);

  /* ---------------------------------------------------------------- */
  /* NetAnim (optional)                                               */
  /* ---------------------------------------------------------------- */
  AnimationInterface *anim = nullptr;
  if (enableAnim)
    {
      anim = new AnimationInterface (outPrefix + "_anim.xml");
      anim->UpdateNodeDescription (nUAV1, "UAV1"); anim->UpdateNodeColor (nUAV1, 220, 20, 60);
      anim->UpdateNodeDescription (nUAV2, "UAV2"); anim->UpdateNodeColor (nUAV2, 30, 144, 255);
      anim->UpdateNodeDescription (nUAV3, "UAV3"); anim->UpdateNodeColor (nUAV3, 34, 139, 34);
    }

  /* ---------------------------------------------------------------- */
  /* Wireless: 802.11g ad-hoc, Friis path loss at 3.3 GHz.           */
  /* ---------------------------------------------------------------- */
  WifiHelper wifi;
  wifi.SetStandard (WIFI_STANDARD_80211g);
  wifi.SetRemoteStationManager ("ns3::MinstrelWifiManager");

  YansWifiChannelHelper channel;
  channel.SetPropagationDelay ("ns3::ConstantSpeedPropagationDelayModel");
  channel.AddPropagationLoss  ("ns3::FriisPropagationLossModel",
                                "Frequency", DoubleValue (carrierFrequencyHz));

  YansWifiPhyHelper phy;
  phy.SetChannel (channel.Create ());
  phy.Set ("TxPowerStart", DoubleValue (txPowerDbm));
  phy.Set ("TxPowerEnd",   DoubleValue (txPowerDbm));

  WifiMacHelper mac;
  mac.SetType ("ns3::AdhocWifiMac");

  NetDeviceContainer netDevs = wifi.Install (phy, mac, all);

  InternetStackHelper stack;
  stack.Install (all);

  Ipv4AddressHelper addrH;
  addrH.SetBase ("10.3.0.0", "255.255.0.0");
  Ipv4InterfaceContainer ifaces = addrH.Assign (netDevs);

  Ipv4Address addrUAV1 = ifaces.GetAddress (0);
  Ipv4Address addrUAV2 = ifaces.GetAddress (1);
  Ipv4Address addrUAV3 = ifaces.GetAddress (2);

  /* ---------------------------------------------------------------- */
  /* Traffic: each device sends CBR UDP to its own UAV (uplink).      */
  /* Port 9000: devices → UAV1                                        */
  /* Port 9001: devices → UAV2                                        */
  /* Port 9002: devices → UAV3                                        */
  /* ---------------------------------------------------------------- */
  const uint16_t PORT1 = 9000, PORT2 = 9001, PORT3 = 9002;

  auto InstallSink = [&] (Ptr<Node> uav, uint16_t port)
    {
      PacketSinkHelper h ("ns3::UdpSocketFactory",
                          InetSocketAddress (Ipv4Address::GetAny (), port));
      ApplicationContainer s = h.Install (uav);
      s.Start (Seconds (0.0)); s.Stop (Seconds (simDuration));
    };

  auto InstallSources = [&] (NodeContainer &devs, Ipv4Address uavAddr,
                              uint16_t port)
    {
      for (uint32_t i = 0; i < devs.GetN (); ++i)
        {
          OnOffHelper oo ("ns3::UdpSocketFactory",
                          InetSocketAddress (uavAddr, port));
          oo.SetAttribute ("DataRate",   StringValue (deviceDataRate));
          oo.SetAttribute ("PacketSize", UintegerValue (dataPacketSize));
          oo.SetAttribute ("OnTime",
                           StringValue ("ns3::ConstantRandomVariable[Constant=1]"));
          oo.SetAttribute ("OffTime",
                           StringValue ("ns3::ConstantRandomVariable[Constant=0]"));
          ApplicationContainer app = oo.Install (devs.Get (i));
          app.Start (Seconds (0.1)); app.Stop (Seconds (simDuration));
        }
    };

  InstallSink    (nUAV1, PORT1);
  InstallSources (devs1, addrUAV1, PORT1);

  InstallSink    (nUAV2, PORT2);
  InstallSources (devs2, addrUAV2, PORT2);

  InstallSink    (nUAV3, PORT3);
  InstallSources (devs3, addrUAV3, PORT3);

  /* ---------------------------------------------------------------- */
  /* FlowMonitor                                                      */
  /* ---------------------------------------------------------------- */
  FlowMonitorHelper fmH;
  Ptr<FlowMonitor>  monitor = fmH.InstallAll ();
  Ptr<Ipv4FlowClassifier> cls =
      DynamicCast<Ipv4FlowClassifier> (fmH.GetClassifier ());

  Simulator::Stop (Seconds (simDuration + 0.5));
  Simulator::Run ();
  monitor->CheckForLostPackets ();

  auto stats = monitor->GetFlowStats ();

  Agg agg1, agg2, agg3;
  for (auto &kv : stats)
    {
      Ipv4FlowClassifier::FiveTuple t = cls->FindFlow (kv.first);
      if      (t.destinationPort == PORT1) AccumulateFlow (agg1, kv.second);
      else if (t.destinationPort == PORT2) AccumulateFlow (agg2, kv.second);
      else if (t.destinationPort == PORT3) AccumulateFlow (agg3, kv.second);
    }

  /* ---------------------------------------------------------------- */
  /* Per-UAV metrics                                                  */
  /* ---------------------------------------------------------------- */
  double drKbps = ParseToKbps (deviceDataRate);

  double d1 = AvgSlantDistM (nUAV1, devs1);
  double d2 = AvgSlantDistM (nUAV2, devs2);
  double d3 = AvgSlantDistM (nUAV3, devs3);

  double inj1 = uav1Devices * drKbps;
  double inj2 = uav2Devices * drKbps;
  double inj3 = uav3Devices * drKbps;

  /* True application-level loss: 1 - rx_throughput / injected_load. */
  /* FlowMonitor pkt_loss_rate underestimates true loss under heavy   */
  /* MAC congestion (as demonstrated for Real2); use this instead.    */
  auto TrueLoss = [&] (const Agg &a, double inj) -> double {
    return inj > 0.0 ? std::max (0.0, 1.0 - ThroughputKbps (a, simDuration) / inj) : 0.0;
  };

  /* ---------------------------------------------------------------- */
  /* Output                                                           */
  /* ---------------------------------------------------------------- */
  /* Extract bare scene name from outPrefix (strip any directory path). */
  std::string sceneName = outPrefix;
  {
    size_t last = outPrefix.find_last_of ("/\\");
    if (last != std::string::npos)
      sceneName = outPrefix.substr (last + 1);
  }

  std::ofstream out (outPrefix + "_sim3_telemetry.csv");
  out << "scene,"
      << "uav1_device_count,uav1_altitude_m,uav1_avg_slant_dist_m,"
      << "uav1_injected_load_kbps,uav1_rx_throughput_kbps,"
      << "uav1_avg_e2e_delay_ms,uav1_true_loss_rate,"
      << "uav2_device_count,uav2_altitude_m,uav2_avg_slant_dist_m,"
      << "uav2_injected_load_kbps,uav2_rx_throughput_kbps,"
      << "uav2_avg_e2e_delay_ms,uav2_true_loss_rate,"
      << "uav3_device_count,uav3_altitude_m,uav3_avg_slant_dist_m,"
      << "uav3_injected_load_kbps,uav3_rx_throughput_kbps,"
      << "uav3_avg_e2e_delay_ms,uav3_true_loss_rate\n";

  out << sceneName                                        << ","
      << uav1Devices << "," << uav1Z << "," << d1 << ","
      << inj1 << ","
      << ThroughputKbps (agg1, simDuration)              << ","
      << AvgDelayMs (agg1)                               << ","
      << TrueLoss (agg1, inj1)                           << ","
      << uav2Devices << "," << uav2Z << "," << d2 << ","
      << inj2 << ","
      << ThroughputKbps (agg2, simDuration)              << ","
      << AvgDelayMs (agg2)                               << ","
      << TrueLoss (agg2, inj2)                           << ","
      << uav3Devices << "," << uav3Z << "," << d3 << ","
      << inj3 << ","
      << ThroughputKbps (agg3, simDuration)              << ","
      << AvgDelayMs (agg3)                               << ","
      << TrueLoss (agg3, inj3)                           << "\n";
  out.close ();

  if (anim != nullptr) delete anim;
  Simulator::Destroy ();
  return 0;
}
