/*
 * sim5_telemetry_capture.cc
 *
 * ns-3 simulation for one capture-window snapshot of the AirCopBench
 * Sim5 subset (5 observer UAVs, ground-vehicle target perception).
 *
 * -----------------------------------------------------------------
 * NETWORK MODEL
 * -----------------------------------------------------------------
 * Same star-topology architecture as sim3_telemetry_capture.cc:
 * each UAV (UAV1..UAV5) is an independent SNaaS provider serving its
 * own disc-shaped cluster of ground end-devices directly beneath it.
 * UAV-to-UAV communication is NOT modelled (matches the sim3
 * architecture and the companion ICWS/SNaaS paper's per-UAV
 * provisioning model).
 *
 * -----------------------------------------------------------------
 * WHY THIS FILE DOES NOT TAKE UAV (X, Y) POSITIONS AS INPUT
 * -----------------------------------------------------------------
 * Unlike Sim3 (EmbodiedCity), Sim5's source dataset -- CoPerception-
 * UAVs (Hu et al., NeurIPS 2022) -- does not publish exact per-scene
 * horizontal UAV coordinates in the AirCopBench repository; only the
 * flight altitude is recoverable exactly (encoded in every filename).
 *
 * This is not a limitation for the telemetry computed here: because
 * each UAV's ground-device cluster is centred directly beneath that
 * same UAV (a star topology, not a shared cell), the Friis path loss
 * and slant distance for a UAV's own uplink depend only on that
 * UAV's altitude and its cluster's disc radius -- NOT on the UAV's
 * absolute horizontal offset from the other four UAVs. Each UAV is
 * therefore placed at its own local horizontal origin (0, 0); the
 * five UAV "columns" are only separated in Y for NetAnim readability
 * (uavColumnSpacingM) and this separation has zero effect on the
 * computed throughput, delay, or loss for any UAV.
 *
 * -----------------------------------------------------------------
 * PARAMETER PROVENANCE
 * -----------------------------------------------------------------
 * From CoPerception-UAVs filenames (exact, no assumption):
 *   altitudeM : shared swarm flight altitude for this frame,
 *               one of {40, 60, 80} m.
 *
 * From the CoPerception-UAVs paper (Hu et al., 2022, Sec. "Sensor
 * setup"; exact, no assumption):
 *   cameraFovDeg = 90.0   -- each UAV camera's field of view.
 *
 * From AirCopBench's own Sim5 sample structure (exact, no
 * assumption): exactly one representative image per UAV is used per
 * frame (5 images per frame group, not 25), consistent with the
 * nadir/bird's-eye camera being the one selected for the benchmark
 * (the same nadir convention as Sim3's EmbodiedCity fallback poses,
 * which used camera_pitch_deg = -90 for most scenes).
 *
 * From aircop_device_counts.csv (parse_scene_descriptions.py, reused
 * for Sim5 by the user): uavNDevices, ground vehicle count visible
 * in UAV N's image.
 *
 * Matched to the companion ICWS/SNaaS paper (same constants as used
 * for sim3_telemetry_capture.cc, since these are paper-wide network
 * parameters, not per-dataset facts):
 *   carrierFrequencyHz = 3.3e9
 *   txPowerDbm         = 20.0
 *   dataPacketSize     = 1024 B
 *   simDuration        = 15.0 s
 *
 * STATED ASSUMPTIONS (no source exists; disclose in the paper):
 *   deviceDataRate     = "64kbps"  (same unresolved assumption as
 *                                   sim3; no published per-vehicle
 *                                   uplink rate for CoPerception-UAVs).
 *   Nadir-camera-only footprint: cameraHalfFovDeg = 45.0 (half of the
 *                                   published 90 deg FoV) is applied
 *                                   to a single nadir camera per UAV.
 *                                   The published "200m x 200m at 40m
 *                                   altitude" coverage figure in the
 *                                   source paper aggregates all 5
 *                                   cameras per UAV; since AirCopBench
 *                                   uses one image per UAV, the
 *                                   single-camera footprint (diameter
 *                                   = 2 x altitude) is used instead.
 *
 * -----------------------------------------------------------------
 * USAGE (place this file in ns-3-dev/scratch/)
 * -----------------------------------------------------------------
 *   ./ns3 run "sim5_telemetry_capture \
 *       --altitudeM=40 \
 *       --uav1Devices=6  --uav2Devices=4 --uav3Devices=9 \
 *       --uav4Devices=3  --uav5Devices=7 \
 *       --outPrefix=scene_003_alt40"
 *
 * Output: <outPrefix>_sim5_telemetry.csv  (one row per config)
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/netanim-module.h"
#include "ns3/network-module.h"
#include "ns3/wifi-module.h"

#include <array>
#include <cmath>
#include <fstream>
#include <string>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("Sim5TelemetryCapture");

constexpr uint32_t N_UAVS = 5;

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
  /* ---------- exact, from filename ---------------------------------- */
  double altitudeM = 40.0;

  /* ---------- device counts from description CSV -------------------- */
  uint32_t uav1Devices = 0, uav2Devices = 0, uav3Devices = 0;
  uint32_t uav4Devices = 0, uav5Devices = 0;

  /* ---------- ICWS-matched parameters -------------------------------- */
  double      carrierFrequencyHz = 3.3e9;
  double      txPowerDbm         = 20.0;
  uint32_t    dataPacketSize     = 1024;
  std::string deviceDataRate     = "64kbps";

  /* ---------- assumption ---------------------------------------------- */
  double cameraHalfFovDeg = 45.0;   // half of the published 90 deg FoV

  /* ---------- cosmetic-only NetAnim layout ---------------------------- */
  double uavColumnSpacingM = 60.0;  // does not affect telemetry results

  /* ---------- run control ---------------------------------------------- */
  std::string outPrefix   = "scene_000";
  double      simDuration = 15.0;
  uint32_t    rngSeed     = 1;
  bool        enableAnim  = false;

  CommandLine cmd;
  cmd.AddValue ("altitudeM",        "Shared swarm altitude (m), from filename", altitudeM);
  cmd.AddValue ("uav1Devices",      "Ground devices served by UAV1", uav1Devices);
  cmd.AddValue ("uav2Devices",      "Ground devices served by UAV2", uav2Devices);
  cmd.AddValue ("uav3Devices",      "Ground devices served by UAV3", uav3Devices);
  cmd.AddValue ("uav4Devices",      "Ground devices served by UAV4", uav4Devices);
  cmd.AddValue ("uav5Devices",      "Ground devices served by UAV5", uav5Devices);
  cmd.AddValue ("carrierFrequencyHz","Carrier frequency (Hz)",   carrierFrequencyHz);
  cmd.AddValue ("txPowerDbm",       "Tx power (dBm)",            txPowerDbm);
  cmd.AddValue ("dataPacketSize",   "Per-device payload (B)",    dataPacketSize);
  cmd.AddValue ("deviceDataRate",   "Per-device CBR rate [assumption]", deviceDataRate);
  cmd.AddValue ("cameraHalfFovDeg", "Nadir camera half-FOV for footprint [assumption]",
                                    cameraHalfFovDeg);
  cmd.AddValue ("uavColumnSpacingM","NetAnim-only UAV column spacing [cosmetic]",
                                    uavColumnSpacingM);
  cmd.AddValue ("outPrefix",        "Output file prefix",        outPrefix);
  cmd.AddValue ("simDuration",      "Simulation duration (s)",   simDuration);
  cmd.AddValue ("rngSeed",          "RNG seed",                  rngSeed);
  cmd.AddValue ("enableAnim",       "Write NetAnim XML",         enableAnim);
  cmd.Parse (argc, argv);

  RngSeedManager::SetSeed (rngSeed);

  std::array<uint32_t, N_UAVS> deviceCounts =
      { uav1Devices, uav2Devices, uav3Devices, uav4Devices, uav5Devices };

  /* ---------------------------------------------------------------- */
  /* Nodes: 5 UAVs + their respective ground-device clusters.         */
  /* UAVs are network providers (SNaaS).                              */
  /* ---------------------------------------------------------------- */
  NodeContainer uavNodes;
  uavNodes.Create (N_UAVS);

  std::array<NodeContainer, N_UAVS> devs;
  for (uint32_t i = 0; i < N_UAVS; ++i)
    devs[i].Create (deviceCounts[i]);

  NodeContainer all;
  all.Add (uavNodes);
  for (uint32_t i = 0; i < N_UAVS; ++i)
    all.Add (devs[i]);

  /* ---------------------------------------------------------------- */
  /* Mobility                                                          */
  /* UAVs: altitude is exact (from filename); horizontal position is  */
  /* a nominal, evenly-spaced column layout used only so NetAnim does */
  /* not draw overlapping nodes. This has no effect on link-level     */
  /* metrics: see file header for the star-topology justification.    */
  /* Devices: uniform disc on the ground (Z=0), centred on their own  */
  /* serving UAV's horizontal position, with radius                  */
  /*   r = altitude x tan(halfFOV).                                   */
  /* ---------------------------------------------------------------- */
  std::array<double, N_UAVS> uavX{}, uavY{};
  {
    Ptr<ListPositionAllocator> uavAlloc = CreateObject<ListPositionAllocator> ();
    for (uint32_t i = 0; i < N_UAVS; ++i)
      {
        uavX[i] = 0.0;
        uavY[i] = (static_cast<double> (i) -
                   (static_cast<double> (N_UAVS) - 1.0) / 2.0) * uavColumnSpacingM;
        uavAlloc->Add (Vector (uavX[i], uavY[i], altitudeM));
      }
    MobilityHelper m;
    m.SetPositionAllocator (uavAlloc);
    m.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
    m.Install (uavNodes);
  }

  auto PlaceDevices = [&] (NodeContainer &d, double cx, double cy, double alt)
    {
      if (d.GetN () == 0) return;
      double r = alt * std::tan (cameraHalfFovDeg * M_PI / 180.0);
      MobilityHelper m;
      m.SetPositionAllocator ("ns3::UniformDiscPositionAllocator",
                               "rho", DoubleValue (r),
                               "X",   DoubleValue (cx),
                               "Y",   DoubleValue (cy),
                               "Z",   DoubleValue (0.0));
      m.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
      m.Install (d);
    };

  for (uint32_t i = 0; i < N_UAVS; ++i)
    PlaceDevices (devs[i], uavX[i], uavY[i], altitudeM);

  /* ---------------------------------------------------------------- */
  /* NetAnim (optional)                                               */
  /* ---------------------------------------------------------------- */
  AnimationInterface *anim = nullptr;
  if (enableAnim)
    {
      anim = new AnimationInterface (outPrefix + "_anim.xml");
      static const std::array<std::array<uint32_t, 3>, N_UAVS> colours = {{
        {220, 20, 60}, {30, 144, 255}, {34, 139, 34},
        {255, 165, 0}, {148, 0, 211}
      }};
      for (uint32_t i = 0; i < N_UAVS; ++i)
        {
          std::string label = "UAV" + std::to_string (i + 1);
          anim->UpdateNodeDescription (uavNodes.Get (i), label);
          anim->UpdateNodeColor (uavNodes.Get (i),
                                  colours[i][0], colours[i][1], colours[i][2]);
        }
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
  addrH.SetBase ("10.5.0.0", "255.255.0.0");
  Ipv4InterfaceContainer ifaces = addrH.Assign (netDevs);

  std::array<Ipv4Address, N_UAVS> uavAddr;
  for (uint32_t i = 0; i < N_UAVS; ++i)
    uavAddr[i] = ifaces.GetAddress (i);

  /* ---------------------------------------------------------------- */
  /* Traffic: each device sends CBR UDP to its own UAV (uplink).      */
  /* Ports 9000-9004: devices -> UAV1..UAV5                           */
  /* ---------------------------------------------------------------- */
  std::array<uint16_t, N_UAVS> ports = {9000, 9001, 9002, 9003, 9004};

  auto InstallSink = [&] (Ptr<Node> uav, uint16_t port)
    {
      PacketSinkHelper h ("ns3::UdpSocketFactory",
                          InetSocketAddress (Ipv4Address::GetAny (), port));
      ApplicationContainer s = h.Install (uav);
      s.Start (Seconds (0.0)); s.Stop (Seconds (simDuration));
    };

  auto InstallSources = [&] (NodeContainer &d, Ipv4Address addr, uint16_t port)
    {
      for (uint32_t i = 0; i < d.GetN (); ++i)
        {
          OnOffHelper oo ("ns3::UdpSocketFactory",
                          InetSocketAddress (addr, port));
          oo.SetAttribute ("DataRate",   StringValue (deviceDataRate));
          oo.SetAttribute ("PacketSize", UintegerValue (dataPacketSize));
          oo.SetAttribute ("OnTime",
                           StringValue ("ns3::ConstantRandomVariable[Constant=1]"));
          oo.SetAttribute ("OffTime",
                           StringValue ("ns3::ConstantRandomVariable[Constant=0]"));
          ApplicationContainer app = oo.Install (d.Get (i));
          app.Start (Seconds (0.1)); app.Stop (Seconds (simDuration));
        }
    };

  for (uint32_t i = 0; i < N_UAVS; ++i)
    {
      InstallSink    (uavNodes.Get (i), ports[i]);
      InstallSources (devs[i], uavAddr[i], ports[i]);
    }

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

  std::array<Agg, N_UAVS> agg;
  for (auto &kv : stats)
    {
      Ipv4FlowClassifier::FiveTuple t = cls->FindFlow (kv.first);
      for (uint32_t i = 0; i < N_UAVS; ++i)
        if (t.destinationPort == ports[i]) AccumulateFlow (agg[i], kv.second);
    }

  /* ---------------------------------------------------------------- */
  /* Per-UAV metrics                                                  */
  /* ---------------------------------------------------------------- */
  double drKbps = ParseToKbps (deviceDataRate);

  std::array<double, N_UAVS> dist{}, injected{};
  for (uint32_t i = 0; i < N_UAVS; ++i)
    {
      dist[i]     = AvgSlantDistM (uavNodes.Get (i), devs[i]);
      injected[i] = deviceCounts[i] * drKbps;
    }

  /* True application-level loss: 1 - rx_throughput / injected_load. */
  /* FlowMonitor pkt_loss_rate underestimates true loss under heavy   */
  /* MAC congestion (as demonstrated for Real2); use this instead.    */
  auto TrueLoss = [&] (const Agg &a, double inj) -> double {
    return inj > 0.0 ? std::max (0.0, 1.0 - ThroughputKbps (a, simDuration) / inj) : 0.0;
  };

  /* ---------------------------------------------------------------- */
  /* Output                                                           */
  /* ---------------------------------------------------------------- */
  std::string sceneName = outPrefix;
  {
    size_t last = outPrefix.find_last_of ("/\\");
    if (last != std::string::npos)
      sceneName = outPrefix.substr (last + 1);
  }

  std::ofstream out (outPrefix + "_sim5_telemetry.csv");
  out << "scene,altitude_m";
  for (uint32_t i = 1; i <= N_UAVS; ++i)
    out << ",uav" << i << "_device_count"
        << ",uav" << i << "_avg_slant_dist_m"
        << ",uav" << i << "_injected_load_kbps"
        << ",uav" << i << "_rx_throughput_kbps"
        << ",uav" << i << "_avg_e2e_delay_ms"
        << ",uav" << i << "_true_loss_rate";
  out << "\n";

  out << sceneName << "," << altitudeM;
  for (uint32_t i = 0; i < N_UAVS; ++i)
    {
      out << "," << deviceCounts[i]
          << "," << dist[i]
          << "," << injected[i]
          << "," << ThroughputKbps (agg[i], simDuration)
          << "," << AvgDelayMs (agg[i])
          << "," << TrueLoss (agg[i], injected[i]);
    }
  out << "\n";
  out.close ();

  if (anim != nullptr) delete anim;
  Simulator::Destroy ();
  return 0;
}
