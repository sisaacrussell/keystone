/**
 * Clean, hairline Geist-styled SVG architecture diagrams matching keystone.armstr.ng.
 * Every color uses CSS custom properties from global.css so light and dark themes adapt automatically.
 */

function DiagramFrame({
  title,
  caption,
  children,
}: {
  title: string;
  caption: string;
  children: React.ReactNode;
}) {
  return (
    <figure className="not-prose my-6">
      <div className="overflow-x-auto rounded-xl border border-fd-border bg-fd-card p-4 sm:p-5">
        <div className="mb-3 flex items-center justify-between gap-2">
          <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-fd-muted-foreground">
            {title}
          </span>
          <span className="font-mono text-[11px] text-fd-muted-foreground">Local LAN</span>
        </div>
        {children}
      </div>
      <figcaption className="mt-2.5 text-center text-xs text-fd-muted-foreground">{caption}</figcaption>
    </figure>
  );
}

/** Ports & protocol flow between UniFi Protect, Keystone, and an optional vision backend. */
export function NetworkDiagram() {
  return (
    <DiagramFrame
      title="Network & port map"
      caption="UDP 10001 is only needed once for initial discovery; after adoption all traffic uses pinned TLS over TCP."
    >
      <svg
        viewBox="0 0 760 278"
        role="img"
        aria-label="Network diagram showing TCP and UDP ports between UniFi Protect, Keystone, and an optional vision model server"
        className="h-auto w-full min-w-[540px] font-sans"
      >
        <defs>
          <marker id="ks-arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1 L 9 5 L 1 9 z" fill="var(--color-fd-primary)" />
          </marker>
          <marker id="ks-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 1 1 L 9 5 L 1 9 z" fill="var(--color-fd-muted-foreground)" />
          </marker>
        </defs>

        {/* Left box: UniFi Protect Console */}
        <rect x="8" y="20" width="176" height="236" rx="10" fill="var(--color-fd-secondary)" stroke="var(--color-fd-border)" strokeWidth="1.25" />
        <circle cx="28" cy="44" r="4" fill="var(--color-fd-success)" />
        <text x="40" y="48" fontSize="13" fontWeight="600" fill="var(--color-fd-foreground)">UniFi Protect</text>
        <text x="22" y="68" fontSize="11" fill="var(--color-fd-muted-foreground)">UDM / UNVR / Cloud Key</text>
        <line x1="22" y1="84" x2="170" y2="84" stroke="var(--color-fd-border)" />
        <text x="22" y="106" fontSize="11" fill="var(--color-fd-muted-foreground)">• Adopts AI Key &amp; AI Port</text>
        <text x="22" y="126" fontSize="11" fill="var(--color-fd-muted-foreground)">• Sends clips &amp; queries</text>
        <text x="22" y="146" fontSize="11" fill="var(--color-fd-muted-foreground)">• Queries pgvector DB</text>
        <text x="22" y="166" fontSize="11" fill="var(--color-fd-muted-foreground)">• Receives captions, tags,</text>
        <text x="30" y="182" fontSize="11" fill="var(--color-fd-muted-foreground)">faces, plates &amp; alerts</text>

        {/* Middle box: Keystone Host */}
        <rect x="348" y="20" width="200" height="236" rx="10" fill="var(--color-fd-card)" stroke="var(--color-fd-primary)" strokeWidth="1.5" />
        <rect x="364" y="34" width="168" height="24" rx="6" fill="var(--color-fd-primary)" fillOpacity="0.12" />
        <text x="448" y="50" textAnchor="middle" fontSize="12.5" fontWeight="600" fill="var(--color-fd-primary)">Keystone Host</text>
        <text x="364" y="76" fontSize="11" fill="var(--color-fd-muted-foreground)">Linux / Docker / HA OS / macOS</text>
        <line x1="364" y1="88" x2="532" y2="88" stroke="var(--color-fd-border)" />
        <text x="364" y="108" fontSize="11" fontWeight="500" fill="var(--color-fd-foreground)">Virtual AI Key</text>
        <text x="364" y="124" fontSize="10.5" fill="var(--color-fd-muted-foreground)">CLIP · Faces · LPR · Whisper</text>
        <text x="364" y="148" fontSize="11" fontWeight="500" fill="var(--color-fd-foreground)">Virtual AI Port (optional)</text>
        <text x="364" y="164" fontSize="10.5" fill="var(--color-fd-muted-foreground)">YOLOX · D-FINE · YAMNet · FLV</text>
        <text x="364" y="188" fontSize="11" fontWeight="500" fill="var(--color-fd-foreground)">PostgreSQL + pgvector</text>
        <text x="364" y="204" fontSize="10.5" fill="var(--color-fd-muted-foreground)">TLS search index (TCP 5432)</text>
        <text x="364" y="232" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-fd-muted-foreground)">Dashboard :8088 (127.0.0.1)</text>

        {/* Right box: Optional Vision Server */}
        <rect x="602" y="48" width="150" height="176" rx="10" fill="var(--color-fd-secondary)" stroke="var(--color-fd-border)" strokeWidth="1.25" strokeDasharray="4 3" />
        <text x="616" y="74" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">Vision Model</text>
        <text x="616" y="91" fontSize="10.5" fill="var(--color-fd-muted-foreground)">Optional · captions only</text>
        <line x1="616" y1="104" x2="738" y2="104" stroke="var(--color-fd-border)" />
        <text x="616" y="126" fontSize="11" fill="var(--color-fd-muted-foreground)">• Ollama / LM Studio</text>
        <text x="616" y="146" fontSize="11" fill="var(--color-fd-muted-foreground)">• Built-in OpenVINO</text>
        <text x="616" y="166" fontSize="11" fill="var(--color-fd-muted-foreground)">• OpenAI / Anthropic</text>
        <text x="616" y="186" fontSize="11" fill="var(--color-fd-muted-foreground)">• Gemini / MLX-VLM</text>

        {/* Arrow 1: Protect -> Keystone */}
        <line x1="184" y1="62" x2="342" y2="62" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-arrow-blue)" />
        <text x="266" y="54" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-fd-primary)">TCP 8080 · 443 · 5432</text>
        <text x="266" y="76" textAnchor="middle" fontSize="10" fill="var(--color-fd-muted-foreground)">Adopt &amp; pgvector TLS</text>

        {/* Arrow 2: Keystone -> Protect */}
        <line x1="348" y1="132" x2="190" y2="132" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-arrow-blue)" />
        <text x="266" y="123" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-fd-primary)">TCP 7442–7444</text>
        <text x="266" y="146" textAnchor="middle" fontSize="10" fill="var(--color-fd-muted-foreground)">UCP4 · Search · Media</text>

        {/* Arrow 3: Keystone -> Protect AI Port */}
        <line x1="348" y1="184" x2="190" y2="184" stroke="var(--color-fd-muted-foreground)" strokeWidth="1.25" markerEnd="url(#ks-arrow-muted)" />
        <text x="266" y="176" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-fd-muted-foreground)">TCP 7550/7551 · 7447</text>
        <text x="266" y="198" textAnchor="middle" fontSize="10" fill="var(--color-fd-muted-foreground)">AI Port FLV &amp; RTSP</text>

        {/* Arrow 4: UDP 10001 Discovery */}
        <line x1="190" y1="234" x2="342" y2="234" stroke="var(--color-fd-muted-foreground)" strokeWidth="1.25" strokeDasharray="4 3" markerStart="url(#ks-arrow-muted)" markerEnd="url(#ks-arrow-muted)" />
        <text x="266" y="226" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-fd-muted-foreground)">UDP 10001</text>
        <text x="266" y="248" textAnchor="middle" fontSize="10" fill="var(--color-fd-muted-foreground)">Initial discovery only</text>

        {/* Arrow 5: Keystone -> Vision */}
        <line x1="548" y1="136" x2="596" y2="136" stroke="var(--color-fd-muted-foreground)" strokeWidth="1.25" strokeDasharray="4 3" markerEnd="url(#ks-arrow-muted)" />
        <text x="572" y="128" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-fd-muted-foreground)">HTTP</text>
      </svg>
    </DiagramFrame>
  );
}

/** Shows which cameras need only the virtual AI Key vs the virtual AI Port + AI Key. */
export function CameraFlowDiagram() {
  return (
    <DiagramFrame
      title="AI Key vs AI Port by camera"
      caption="UniFi G4 and newer already run smart detections, so they only need Keystone's virtual AI Key. Third-party ONVIF and pre-G4 UniFi cameras pair with the virtual AI Port first."
    >
      <svg
        viewBox="0 0 760 220"
        role="img"
        aria-label="Diagram showing UniFi G4, G5 and G6 cameras flowing through Protect to Keystone's virtual AI Key, while ONVIF, G3 and Nest cameras pair with Keystone's virtual AI Port first"
        className="h-auto w-full min-w-[540px] font-sans"
      >
        <defs>
          <marker id="ks-cam-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 1 1 L 9 5 L 1 9 z" fill="var(--color-fd-primary)" />
          </marker>
          <marker id="ks-cam-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 1 1 L 9 5 L 1 9 z" fill="var(--color-fd-muted-foreground)" />
          </marker>
        </defs>

        {/* Track 1: UniFi G4/G5/G6 */}
        <rect x="8" y="16" width="214" height="82" rx="10" fill="var(--color-fd-secondary)" stroke="var(--color-fd-border)" strokeWidth="1.25" />
        <text x="24" y="40" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">UniFi G4 / G5 / G6</text>
        <text x="24" y="58" fontSize="11" fill="var(--color-fd-muted-foreground)">Cameras with smart detections</text>
        <text x="24" y="78" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-fd-success)">No AI Port needed</text>

        {/* Track 2: ONVIF / G3 / Nest */}
        <rect x="8" y="122" width="214" height="82" rx="10" fill="var(--color-fd-secondary)" stroke="var(--color-fd-border)" strokeWidth="1.25" />
        <text x="24" y="146" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">ONVIF · G3 · Nest</text>
        <text x="24" y="164" fontSize="11" fill="var(--color-fd-muted-foreground)">Reolink, Amcrest, Scrypted, etc.</text>
        <text x="24" y="184" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-fd-primary)">Pair up to 10 HD / AI Port</text>

        {/* Virtual AI Port box (bottom track only) */}
        <rect x="272" y="122" width="194" height="82" rx="10" fill="var(--color-fd-card)" stroke="var(--color-fd-primary)" strokeWidth="1.5" />
        <text x="288" y="146" fontSize="12.5" fontWeight="600" fill="var(--color-fd-primary)">Virtual AI Port</text>
        <text x="288" y="164" fontSize="11" fill="var(--color-fd-muted-foreground)">Person · Vehicle · Animal</text>
        <text x="288" y="182" fontSize="11" fill="var(--color-fd-muted-foreground)">Packages · 9 Audio Alarms</text>

        {/* Right: Virtual AI Key (serves both tracks) */}
        <rect x="520" y="16" width="232" height="188" rx="10" fill="var(--color-fd-card)" stroke="var(--color-fd-primary)" strokeWidth="1.5" />
        <rect x="536" y="30" width="200" height="24" rx="6" fill="var(--color-fd-primary)" fillOpacity="0.12" />
        <text x="636" y="46" textAnchor="middle" fontSize="12.5" fontWeight="600" fill="var(--color-fd-primary)">Virtual AI Key</text>
        <text x="536" y="74" fontSize="11" fill="var(--color-fd-muted-foreground)">Enriches every camera in Protect:</text>
        <text x="536" y="98" fontSize="11" fill="var(--color-fd-foreground)">• Find Anything search (CLIP)</text>
        <text x="536" y="118" fontSize="11" fill="var(--color-fd-foreground)">• Written event descriptions</text>
        <text x="536" y="138" fontSize="11" fill="var(--color-fd-foreground)">• Speech transcripts (Whisper)</text>
        <text x="536" y="158" fontSize="11" fill="var(--color-fd-foreground)">• Faces &amp; Enhance Face</text>
        <text x="536" y="178" fontSize="11" fill="var(--color-fd-foreground)">• License plate recognition</text>

        {/* Connectors */}
        <line x1="222" y1="57" x2="514" y2="57" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-cam-arrow)" />
        <text x="368" y="48" textAnchor="middle" fontSize="10.5" fill="var(--color-fd-muted-foreground)">Native Protect smart events</text>

        <line x1="222" y1="163" x2="266" y2="163" stroke="var(--color-fd-muted-foreground)" strokeWidth="1.5" markerEnd="url(#ks-cam-muted)" />
        <line x1="466" y1="163" x2="514" y2="163" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-cam-arrow)" />
      </svg>
    </DiagramFrame>
  );
}

/** Shows the 4-stage event description pipeline from Protect event to captions, tags & notifications. */
export function VisionPipelineDiagram() {
  return (
    <DiagramFrame
      title="Event caption pipeline"
      caption="Keystone samples chronological frames across detection phases and maps tags to Protect's native vocabulary."
    >
      <svg
        viewBox="0 0 760 132"
        role="img"
        aria-label="Four-stage pipeline: Protect detection event, frame sampler with camera hints and cross-camera context, vision model, and Protect timeline captions, tags, and webhooks"
        className="h-auto w-full min-w-[560px] font-sans"
      >
        <defs>
          <marker id="ks-pipe-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 1 1 L 9 5 L 1 9 z" fill="var(--color-fd-primary)" />
          </marker>
        </defs>

        {/* Step 1 */}
        <rect x="8" y="14" width="160" height="104" rx="10" fill="var(--color-fd-secondary)" stroke="var(--color-fd-border)" strokeWidth="1.25" />
        <text x="22" y="38" fontSize="11" fontFamily="var(--font-mono)" fill="var(--color-fd-primary)">1 · EVENT</text>
        <text x="22" y="58" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">Protect Clip</text>
        <text x="22" y="78" fontSize="11" fill="var(--color-fd-muted-foreground)">Smart detection</text>
        <text x="22" y="95" fontSize="11" fill="var(--color-fd-muted-foreground)">+ keyMoment</text>

        {/* Step 2 */}
        <rect x="202" y="14" width="168" height="104" rx="10" fill="var(--color-fd-card)" stroke="var(--color-fd-border)" strokeWidth="1.25" />
        <text x="216" y="38" fontSize="11" fontFamily="var(--font-mono)" fill="var(--color-fd-primary)">2 · PREPARE</text>
        <text x="216" y="58" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">Frames + Context</text>
        <text x="216" y="78" fontSize="11" fill="var(--color-fd-muted-foreground)">Detection phases</text>
        <text x="216" y="95" fontSize="11" fill="var(--color-fd-muted-foreground)">Hints · 90 s sightings</text>

        {/* Step 3 */}
        <rect x="404" y="14" width="160" height="104" rx="10" fill="var(--color-fd-card)" stroke="var(--color-fd-primary)" strokeWidth="1.5" />
        <text x="418" y="38" fontSize="11" fontFamily="var(--font-mono)" fill="var(--color-fd-primary)">3 · CAPTION</text>
        <text x="418" y="58" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">Vision Model</text>
        <text x="418" y="78" fontSize="11" fill="var(--color-fd-muted-foreground)">Ollama · OpenVINO</text>
        <text x="418" y="95" fontSize="11" fill="var(--color-fd-muted-foreground)">OpenAI · Anthropic</text>

        {/* Step 4 */}
        <rect x="598" y="14" width="154" height="104" rx="10" fill="var(--color-fd-secondary)" stroke="var(--color-fd-border)" strokeWidth="1.25" />
        <text x="612" y="38" fontSize="11" fontFamily="var(--font-mono)" fill="var(--color-fd-success)">4 · DELIVER</text>
        <text x="612" y="58" fontSize="12.5" fontWeight="600" fill="var(--color-fd-foreground)">Protect &amp; Alerts</text>
        <text x="612" y="78" fontSize="11" fill="var(--color-fd-muted-foreground)">Caption + ramTags</text>
        <text x="612" y="95" fontSize="11" fill="var(--color-fd-muted-foreground)">MQTT · Webhooks</text>

        {/* Arrows */}
        <line x1="168" y1="66" x2="196" y2="66" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-pipe-arrow)" />
        <line x1="370" y1="66" x2="398" y2="66" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-pipe-arrow)" />
        <line x1="564" y1="66" x2="592" y2="66" stroke="var(--color-fd-primary)" strokeWidth="1.5" markerEnd="url(#ks-pipe-arrow)" />
      </svg>
    </DiagramFrame>
  );
}
