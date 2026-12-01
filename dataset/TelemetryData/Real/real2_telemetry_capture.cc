/*
 * real2_telemetry_capture.cc
 *
 * ns-3 simulation for one 15-second capture window of the AirCopBench
 * real-world subset (MDMT, 2 UAVs).  One run per scene.
 *
 * Topology: each UAV is a direct one-hop sink for the devices counted
 * in its own image.  Two independent UAV-to-UAV flows are added when
 * the scene's annotation flags a collaboration event in that direction.
 * No relay structure exists; the two-node pair forms a single-hop
 * CSMA/CA ad-hoc network.
 *
 * -----------------------------------------------------------------
 * PARAMETER PROVENANCE (every number is traceable to one of these)
 * -----------------------------------------------------------------
 * From AirCopBench real annotations (Real2_Sample.json):
 *   uav1Devices / uav2Devices : Object_count per UAV per scene
 *   event1to2 / event2to1    : Collaboration_when + Collaboration_who
 *   altitude1M / altitude2M  : Degradation field -> 40/70/100 m tier
 *                              (heuristic; see parse_real2_annotations.py)
 *
 * From your scene descriptions CSV (parse_scene_descriptions.py output):
 *   uav1Devices / uav2Devices are overridden by description-based
 *   device counts when a match exists (people + vehicles + buildings
 *   + 4 invisible baseline).
 *
 * Matched to the companion ICWS/SNaaS paper (Section VI-B):
 *   carrierFrequencyHz = 3.3e9   (AERPAW A2G band)
 *   txPowerDbm         = 20.0    (Pt in the paper)
 *   devicePacketSize   = 1024 B  (1 kB data packet in the paper)
 *   simDuration        = 15.0 s  (AirCopBench capture window)
 *
 * ASSUMPTIONS (no source; stated explicitly for the methods section):
 *   uavSeparationM  = 100.0 m   (MDMT publishes no UAV pose)
 *   cameraHalfFovDeg = 35.0 deg (camera rig not documented by MDMT)
 *   deviceDataRate  = "64kbps"  (typical IoT uplink; no published value)
 *   eventDataRate   = "512kbps" (coordination frame; no published value)
 *
 * MAC caveat: WIFI_STANDARD_80211g MAC timing (SIFS, slot time, DIFS)
 * is defined for 2.4 GHz.  Only the Friis path-loss model is set to
 * 3.3 GHz.  State this in the manuscript.
 *
 * Usage (place this file in ns-3-dev/scratch/):
 *   ./ns3 run "real2_telemetry_capture \
 *       --outPrefix=23-00000001 \
 *       --uav1Active=true  --uav1Devices=25 \
 *       --uav2Active=true  --uav2Devices=35 \
 *       --altitude1M=100   --altitude2M=100 \
 *       --event1to2=true   --event2to1=false"
 *
 * Output: <outPrefix>_real2_telemetry.csv  (one row per scene)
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

NS_LOG_COMPONENT_DEFINE ("Real2TelemetryCapture");

/* ------------------------------------------------------------------ */
/* Helper: parse a DataRate string ("64kbps", "1Mbps", "512000bps")   */
/* into kbps.  std::stod stops at the first non-digit, so "64kbps"    */
/* correctly gives 64.0.                                               */
/* ------------------------------------------------------------------ */
static double
ParseDataRateToKbps (const std::string &s)
{
  double val = std::stod (s);          // leading numeric portion
  if (s.find ("Gbps") != std::string::npos || s.find ("gbps") != std::string::npos)
    return val * 1e6;
  if (s.find ("Mbps") != std::string::npos || s.find ("mbps") != std::string::npos)
    return val * 1e3;
  if (s.find ("bps") != std::string::npos && s.find ("kbps") == std::string::npos
      && s.find ("Kbps") == std::string::npos)
    return val / 1e3;                  // plain bps -> kbps
  return val;                          // kbps (default)
}

/* ------------------------------------------------------------------ */
/* Aggregate per-flow stats from FlowMonitor into one bucket.         */
/* ------------------------------------------------------------------ */
struct Agg
{
  double rxBytes   = 0.0;
  double rxPackets = 0.0;   // used as denominator for per-packet delay
  double delaySum  = 0.0;   // sum of per-packet end-to-end delays (s)
  double lostPkts  = 0.0;
  double txPackets = 0.0;
  uint32_t flows   = 0;
};

static void
AccumulateFlow (Agg &agg, const FlowMonitor::FlowStats &fs)
{
  agg.rxBytes   += fs.rxBytes;
  agg.rxPackets += fs.rxPackets;
  agg.delaySum  += fs.delaySum.GetSeconds ();
  agg.lostPkts  += fs.lostPackets;
  agg.txPackets += fs.txPackets;
  agg.flows     += 1;
}

/* Throughput in kbps over the simulation window. */
static double
ThroughputKbps (const Agg &a, double durationS)
{
  return (a.rxBytes * 8.0 / 1000.0) / durationS;
}

/*
 * Mean end-to-end packet delay in ms.
 * Divides the total delay sum by the total number of RECEIVED PACKETS,
 * not by the number of flows.  Using flows as denominator gives an
 * average per flow, not a per-packet mean -- a different quantity.
 */
static double
AvgDelayMs (const Agg &a)
{
  return a.rxPackets > 0.0 ? (a.delaySum / a.rxPackets) * 1000.0 : 0.0;
}

/* Packet loss rate: lost / transmitted. */
static double
LossRate (const Agg &a)
{
  return a.txPackets > 0.0 ? a.lostPkts / a.txPackets : 0.0;
}

/* Mean 3-D slant distance from a UAV node to all its device nodes. */
static double
AvgSlantDistanceM (Ptr<Node> uavNode, const NodeContainer &devices)
{
  if (devices.GetN () == 0)
    return 0.0;
  Ptr<MobilityModel> uavMob = uavNode->GetObject<MobilityModel> ();
  Vector uavPos = uavMob->GetPosition ();
  double sum = 0.0;
  for (uint32_t i = 0; i < devices.GetN (); ++i)
    {
      Vector devPos = devices.Get (i)->GetObject<MobilityModel> ()->GetPosition ();
      sum += CalculateDistance (uavPos, devPos);
    }
  return sum / static_cast<double> (devices.GetN ());
}

/* ------------------------------------------------------------------ */
int
main (int argc, char *argv[])
{
  /* ---------- annotation-derived (set by the Python orchestrator) -- */
  bool     uav1Active   = true;
  bool     uav2Active   = true;
  uint32_t uav1Devices  = 0;     // device count served by UAV 1
  uint32_t uav2Devices  = 0;     // device count served by UAV 2
  bool     event1to2    = false;  // UAV1 flagged Collaboration_when=Yes, who=UAV2
  bool     event2to1    = false;  // UAV2 flagged Collaboration_when=Yes, who=UAV1

  /* ---------- ICWS-paper parameters (matched for consistency) ------ */
  double      carrierFrequencyHz = 3.3e9;   // AERPAW A2G carrier
  double      txPowerDbm         = 20.0;    // Pt (paper, Section VI-B)
  uint32_t    devicePacketSize   = 1024;    // 1 kB data packet (paper)
  std::string deviceDataRate     = "64kbps";
  uint32_t    eventPacketSize    = 512;
  std::string eventDataRate      = "512kbps";

  /* ---------- ASSUMPTIONS (stated explicitly) ---------------------- */
  double altitude1M      = 40.0;   // UAV1 altitude tier (m); from Degradation
  double altitude2M      = 40.0;   // UAV2 altitude tier (m); from Degradation
  double uavSeparationM  = 100.0;  // inter-UAV distance; MDMT gives no pose
  double cameraHalfFovDeg = 35.0;  // half-FOV for footprint radius; undocumented

  /* ---------- run control ----------------------------------------- */
  std::string outPrefix    = "scene_000";
  double      simDuration  = 15.0;   // seconds; AirCopBench capture window
  uint32_t    rngSeed      = 1;
  bool        enableAnim   = false;

  CommandLine cmd;
  cmd.AddValue ("uav1Active",       "UAV1 annotation present",              uav1Active);
  cmd.AddValue ("uav2Active",       "UAV2 annotation present",              uav2Active);
  cmd.AddValue ("uav1Devices",      "Devices served by UAV1",               uav1Devices);
  cmd.AddValue ("uav2Devices",      "Devices served by UAV2",               uav2Devices);
  cmd.AddValue ("event1to2",        "UAV1->UAV2 collaboration event",       event1to2);
  cmd.AddValue ("event2to1",        "UAV2->UAV1 collaboration event",       event2to1);
  cmd.AddValue ("altitude1M",       "UAV1 altitude (m) [40/70/100]",        altitude1M);
  cmd.AddValue ("altitude2M",       "UAV2 altitude (m) [40/70/100]",        altitude2M);
  cmd.AddValue ("uavSeparationM",   "Inter-UAV distance (m) [assumption]",  uavSeparationM);
  cmd.AddValue ("cameraHalfFovDeg", "Camera half-FOV (deg) [assumption]",   cameraHalfFovDeg);
  cmd.AddValue ("carrierFrequencyHz","Carrier frequency (Hz)",              carrierFrequencyHz);
  cmd.AddValue ("txPowerDbm",       "Tx power (dBm)",                       txPowerDbm);
  cmd.AddValue ("devicePacketSize", "Per-device UDP payload (B)",           devicePacketSize);
  cmd.AddValue ("deviceDataRate",   "Per-device CBR rate [assumption]",     deviceDataRate);
  cmd.AddValue ("eventPacketSize",  "Event-flow UDP payload (B)",           eventPacketSize);
  cmd.AddValue ("eventDataRate",    "Event-flow CBR rate [assumption]",     eventDataRate);
  cmd.AddValue ("outPrefix",        "Output file prefix",                   outPrefix);
  cmd.AddValue ("simDuration",      "Simulation duration (s)",              simDuration);
  cmd.AddValue ("rngSeed",          "RNG seed for device placement",        rngSeed);
  cmd.AddValue ("enableAnim",       "Write NetAnim XML trace",              enableAnim);
  cmd.Parse (argc, argv);

  NS_ABORT_MSG_IF (!uav1Active && !uav2Active,
                   "At least one UAV must be active for this scene.");

  /* Collaboration events require BOTH UAVs to be active. */
  bool event1to2Active = event1to2 && uav1Active && uav2Active;
  bool event2to1Active = event2to1 && uav1Active && uav2Active;

  RngSeedManager::SetSeed (rngSeed);

  /* ---------------------------------------------------------------- */
  /* Nodes                                                             */
  /* ---------------------------------------------------------------- */
  NodeContainer uavNodes;
  std::map<uint32_t, uint32_t> uavIdx;   // UAV id (1/2) -> index in uavNodes
  std::map<uint32_t, double>   uavCx;    // UAV id -> x-coordinate (m)

  if (uav1Active)
    {
      uavIdx[1] = uavNodes.GetN ();  uavCx[1] = 0.0;
      uavNodes.Add (CreateObject<Node> ());
    }
  if (uav2Active)
    {
      uavIdx[2] = uavNodes.GetN ();  uavCx[2] = uavSeparationM;
      uavNodes.Add (CreateObject<Node> ());
    }

  NodeContainer uav1Devs, uav2Devs;
  if (uav1Active) uav1Devs.Create (uav1Devices);
  if (uav2Active) uav2Devs.Create (uav2Devices);

  NodeContainer all;
  all.Add (uavNodes);
  all.Add (uav1Devs);
  all.Add (uav2Devs);

  /* ---------------------------------------------------------------- */
  /* Mobility                                                          */
  /* UAVs: fixed at their altitude, separated along the x-axis.       */
  /* Devices: uniform disc of radius r = h * tan(theta) at ground.    */
  /* r is the camera footprint radius for altitude h and half-FOV     */
  /* theta; this is the region the UAV's image covers, so it bounds   */
  /* the set of devices that UAV can sense.                            */
  /* ---------------------------------------------------------------- */
  {
    Ptr<ListPositionAllocator> uavAlloc = CreateObject<ListPositionAllocator> ();
    if (uav1Active) uavAlloc->Add (Vector (uavCx[1], 0.0, altitude1M));
    if (uav2Active) uavAlloc->Add (Vector (uavCx[2], 0.0, altitude2M));
    MobilityHelper m;
    m.SetPositionAllocator (uavAlloc);
    m.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
    m.Install (uavNodes);
  }

  auto InstallGroundDevices = [&] (NodeContainer &devs, double cx, double altitude)
    {
      if (devs.GetN () == 0) return;
      double r = altitude * std::tan (cameraHalfFovDeg * M_PI / 180.0);
      MobilityHelper m;
      m.SetPositionAllocator ("ns3::UniformDiscPositionAllocator",
                               "rho", DoubleValue (r),
                               "X",   DoubleValue (cx),
                               "Y",   DoubleValue (0.0),
                               "Z",   DoubleValue (0.0));
      m.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
      m.Install (devs);
    };

  if (uav1Active) InstallGroundDevices (uav1Devs, uavCx[1], altitude1M);
  if (uav2Active) InstallGroundDevices (uav2Devs, uavCx[2], altitude2M);

  /* ---------------------------------------------------------------- */
  /* NetAnim (optional)                                                */
  /* ---------------------------------------------------------------- */
  AnimationInterface *anim = nullptr;
  if (enableAnim)
    {
      anim = new AnimationInterface (outPrefix + "_anim.xml");
      if (uav1Active)
        {
          anim->UpdateNodeDescription (uavNodes.Get (uavIdx[1]), "UAV1");
          anim->UpdateNodeColor      (uavNodes.Get (uavIdx[1]), 220, 20, 60);
        }
      if (uav2Active)
        {
          anim->UpdateNodeDescription (uavNodes.Get (uavIdx[2]), "UAV2");
          anim->UpdateNodeColor      (uavNodes.Get (uavIdx[2]), 30, 144, 255);
        }
    }

  /* ---------------------------------------------------------------- */
  /* Wireless channel                                                  */
  /* Friis free-space path loss at 3.3 GHz (AERPAW A2G band, ICWS    */
  /* paper) with 802.11g ad-hoc MAC.  At the altitudes and            */
  /* separations used here (40-100 m) the direct LoS path dominates,  */
  /* making free-space Friis an appropriate first-order channel model. */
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

  NetDeviceContainer netDevices = wifi.Install (phy, mac, all);

  /* ---------------------------------------------------------------- */
  /* Internet stack and IP addressing                                  */
  /* ---------------------------------------------------------------- */
  InternetStackHelper stack;
  stack.Install (all);

  Ipv4AddressHelper addr;
  addr.SetBase ("10.1.0.0", "255.255.0.0");
  Ipv4InterfaceContainer ifaces = addr.Assign (netDevices);

  /* Explicit initialization avoids UB warnings when one UAV is off.  */
  Ipv4Address uav1Addr ("0.0.0.0"), uav2Addr ("0.0.0.0");
  if (uav1Active) uav1Addr = ifaces.GetAddress (uavIdx[1]);
  if (uav2Active) uav2Addr = ifaces.GetAddress (uavIdx[2]);

  /* ---------------------------------------------------------------- */
  /* Applications                                                      */
  /* Port 9000: device-to-UAV uplink (status/sensor data).            */
  /* Port 9001: UAV1 -> UAV2 collaboration event.                     */
  /* Port 9002: UAV2 -> UAV1 collaboration event.                     */
  /* ---------------------------------------------------------------- */
  const uint16_t PORT_DEVICE  = 9000;
  const uint16_t PORT_EV_1TO2 = 9001;
  const uint16_t PORT_EV_2TO1 = 9002;

  /* Sinks on UAVs for device uplink. */
  PacketSinkHelper sinkHelper ("ns3::UdpSocketFactory",
                                InetSocketAddress (Ipv4Address::GetAny (), PORT_DEVICE));
  auto InstallSink = [&] (uint32_t uavId)
    {
      ApplicationContainer s = sinkHelper.Install (uavNodes.Get (uavIdx[uavId]));
      s.Start (Seconds (0.0));
      s.Stop  (Seconds (simDuration));
    };
  if (uav1Active) InstallSink (1);
  if (uav2Active) InstallSink (2);

  /* CBR uplink from each device to its own UAV. */
  auto InstallDeviceSources = [&] (NodeContainer &devs, Ipv4Address uavAddr)
    {
      Address dest (InetSocketAddress (uavAddr, PORT_DEVICE));
      for (uint32_t i = 0; i < devs.GetN (); ++i)
        {
          OnOffHelper onoff ("ns3::UdpSocketFactory", dest);
          onoff.SetAttribute ("DataRate",  StringValue  (deviceDataRate));
          onoff.SetAttribute ("PacketSize",UintegerValue (devicePacketSize));
          onoff.SetAttribute ("OnTime",
                              StringValue ("ns3::ConstantRandomVariable[Constant=1]"));
          onoff.SetAttribute ("OffTime",
                              StringValue ("ns3::ConstantRandomVariable[Constant=0]"));
          ApplicationContainer app = onoff.Install (devs.Get (i));
          app.Start (Seconds (0.1));   // 100 ms warm-up
          app.Stop  (Seconds (simDuration));
        }
    };
  if (uav1Active) InstallDeviceSources (uav1Devs, uav1Addr);
  if (uav2Active) InstallDeviceSources (uav2Devs, uav2Addr);

  /* Collaboration event flows (one per direction, each on own port). */
  auto InstallEventFlow = [&] (uint32_t fromId, uint32_t toId, uint16_t port)
    {
      Ipv4Address toAddr = (toId == 1) ? uav1Addr : uav2Addr;

      PacketSinkHelper evSink ("ns3::UdpSocketFactory",
                                InetSocketAddress (Ipv4Address::GetAny (), port));
      ApplicationContainer s = evSink.Install (uavNodes.Get (uavIdx[toId]));
      s.Start (Seconds (0.0));
      s.Stop  (Seconds (simDuration));

      OnOffHelper onoff ("ns3::UdpSocketFactory", InetSocketAddress (toAddr, port));
      onoff.SetAttribute ("DataRate",  StringValue  (eventDataRate));
      onoff.SetAttribute ("PacketSize",UintegerValue (eventPacketSize));
      onoff.SetAttribute ("OnTime",
                          StringValue ("ns3::ConstantRandomVariable[Constant=1]"));
      onoff.SetAttribute ("OffTime",
                          StringValue ("ns3::ConstantRandomVariable[Constant=0]"));
      ApplicationContainer app = onoff.Install (uavNodes.Get (uavIdx[fromId]));
      app.Start (Seconds (0.1));
      app.Stop  (Seconds (simDuration));
    };

  if (event1to2Active) InstallEventFlow (1, 2, PORT_EV_1TO2);
  if (event2to1Active) InstallEventFlow (2, 1, PORT_EV_2TO1);

  /* ---------------------------------------------------------------- */
  /* FlowMonitor                                                       */
  /* ---------------------------------------------------------------- */
  FlowMonitorHelper fmHelper;
  Ptr<FlowMonitor>  monitor    = fmHelper.InstallAll ();
  Ptr<Ipv4FlowClassifier> cls  =
      DynamicCast<Ipv4FlowClassifier> (fmHelper.GetClassifier ());

  Simulator::Stop (Seconds (simDuration + 0.5));
  Simulator::Run  ();

  monitor->CheckForLostPackets ();
  auto stats = monitor->GetFlowStats ();

  /* ---------------------------------------------------------------- */
  /* Aggregate flows by port (device uplink vs. each event direction)  */
  /* ---------------------------------------------------------------- */
  Agg uav1Agg, uav2Agg, ev1to2Agg, ev2to1Agg;

  for (auto &kv : stats)
    {
      Ipv4FlowClassifier::FiveTuple t = cls->FindFlow (kv.first);
      if (t.destinationPort == PORT_DEVICE)
        {
          if (uav1Active && t.destinationAddress == uav1Addr)
            AccumulateFlow (uav1Agg, kv.second);
          else if (uav2Active && t.destinationAddress == uav2Addr)
            AccumulateFlow (uav2Agg, kv.second);
        }
      else if (t.destinationPort == PORT_EV_1TO2)
        AccumulateFlow (ev1to2Agg, kv.second);
      else if (t.destinationPort == PORT_EV_2TO1)
        AccumulateFlow (ev2to1Agg, kv.second);
    }

  /* ---------------------------------------------------------------- */
  /* Per-UAV slant distance and injected offered load                  */
  /* injectedKbps = N_devices x per-device rate; this is the correct  */
  /* numerator for utilization rho = lambda / mu (M/G/1 model).       */
  /* Using rx_throughput instead would underestimate rho under loss.   */
  /* ---------------------------------------------------------------- */
  double drKbps = ParseDataRateToKbps (deviceDataRate);

  double uav1DistM      = uav1Active
                          ? AvgSlantDistanceM (uavNodes.Get (uavIdx[1]), uav1Devs) : 0.0;
  double uav2DistM      = uav2Active
                          ? AvgSlantDistanceM (uavNodes.Get (uavIdx[2]), uav2Devs) : 0.0;
  double uav1InjKbps    = uav1Active
                          ? static_cast<double> (uav1Devices) * drKbps : 0.0;
  double uav2InjKbps    = uav2Active
                          ? static_cast<double> (uav2Devices) * drKbps : 0.0;

  /* ---------------------------------------------------------------- */
  /* Write telemetry CSV                                               */
  /* ---------------------------------------------------------------- */
  std::ofstream out (outPrefix + "_real2_telemetry.csv");

  out << "scene,"
      << "uav1_active,uav1_device_count,uav1_altitude_m,"
      << "uav1_avg_slant_dist_m,uav1_injected_load_kbps,"
      << "uav1_rx_throughput_kbps,uav1_avg_e2e_delay_ms,uav1_pkt_loss_rate,"
      << "uav2_active,uav2_device_count,uav2_altitude_m,"
      << "uav2_avg_slant_dist_m,uav2_injected_load_kbps,"
      << "uav2_rx_throughput_kbps,uav2_avg_e2e_delay_ms,uav2_pkt_loss_rate,"
      << "ev_1to2_active,ev_1to2_rx_kbps,ev_1to2_avg_e2e_delay_ms,ev_1to2_loss_rate,"
      << "ev_2to1_active,ev_2to1_rx_kbps,ev_2to1_avg_e2e_delay_ms,ev_2to1_loss_rate\n";

  out << outPrefix                                       << ","
      /* UAV 1 */
      << uav1Active                                      << ","
      << uav1Devices                                     << ","
      << altitude1M                                      << ","
      << uav1DistM                                       << ","
      << uav1InjKbps                                     << ","
      << (uav1Active ? ThroughputKbps (uav1Agg, simDuration) : 0.0) << ","
      << (uav1Active ? AvgDelayMs     (uav1Agg)               : 0.0) << ","
      << (uav1Active ? LossRate       (uav1Agg)               : 0.0) << ","
      /* UAV 2 */
      << uav2Active                                      << ","
      << uav2Devices                                     << ","
      << altitude2M                                      << ","
      << uav2DistM                                       << ","
      << uav2InjKbps                                     << ","
      << (uav2Active ? ThroughputKbps (uav2Agg, simDuration) : 0.0) << ","
      << (uav2Active ? AvgDelayMs     (uav2Agg)               : 0.0) << ","
      << (uav2Active ? LossRate       (uav2Agg)               : 0.0) << ","
      /* Event flows */
      << event1to2Active                                 << ","
      << (event1to2Active ? ThroughputKbps (ev1to2Agg, simDuration) : 0.0) << ","
      << (event1to2Active ? AvgDelayMs     (ev1to2Agg)              : 0.0) << ","
      << (event1to2Active ? LossRate       (ev1to2Agg)              : 0.0) << ","
      << event2to1Active                                 << ","
      << (event2to1Active ? ThroughputKbps (ev2to1Agg, simDuration) : 0.0) << ","
      << (event2to1Active ? AvgDelayMs     (ev2to1Agg)              : 0.0) << ","
      << (event2to1Active ? LossRate       (ev2to1Agg)              : 0.0) << "\n";

  out.close ();

  /* ---------------------------------------------------------------- */
  /* Cleanup                                                           */
  /* ---------------------------------------------------------------- */
  if (anim != nullptr) delete anim;
  Simulator::Destroy ();
  return 0;
}
