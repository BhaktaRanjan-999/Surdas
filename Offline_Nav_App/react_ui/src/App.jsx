import { useState, useEffect, useRef } from 'react';
import './index.css';

function App() {
  const [connected, setConnected] = useState(false);
  const [frame, setFrame] = useState(null);
  const [metrics, setMetrics] = useState({ fps: 0, latency: 0 });
  const [obstacles, setObstacles] = useState([]);
  const [logs, setLogs] = useState([{ text: 'System initialized. Listening...', type: 'system', id: Date.now() }]);
  const [emergency, setEmergency] = useState(false);
  
  const wsRef = useRef(null);
  const logsEndRef = useRef(null);

  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  useEffect(() => {
    // Connect to Node.js backend UI websocket port 8080
    const ws = new WebSocket('ws://localhost:8080');
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);

    let emTimeout;

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'frame') {
          setFrame(`data:image/jpeg;base64,${data.image}`);
        } else if (data.type === 'metrics') {
          setMetrics({ fps: Math.round(data.fps), latency: Math.round(data.latency) });
        } else if (data.type === 'obstacles') {
          setObstacles(data.obstacles);
        } else if (data.type === 'stt') {
          setLogs(prev => [...prev, { text: data.text, type: 'user', id: Date.now() }]);
        } else if (data.type === 'event' && data.level === 'emergency') {
          setEmergency(true);
          setLogs(prev => [...prev, { text: data.msg, type: 'alert', id: Date.now() }]);
          clearTimeout(emTimeout);
          emTimeout = setTimeout(() => setEmergency(false), 5000);
        }
      } catch (e) {
        console.error("Error parsing WS message:", e);
      }
    };

    return () => ws.close();
  }, []);

  const renderBoundingBoxes = () => {
    // Assuming a standard 640x480 resolution coming from ESP32
    // We use percentages to ensure they scale with the responsive container
    const frameW = 640;
    const frameH = 480;

    return obstacles.map((obs, idx) => {
      const left = (obs.bbox[0] / frameW) * 100;
      const top = (obs.bbox[1] / frameH) * 100;
      const width = ((obs.bbox[2] - obs.bbox[0]) / frameW) * 100;
      const height = ((obs.bbox[3] - obs.bbox[1]) / frameH) * 100;

      return (
        <div 
          key={idx} 
          className="bbox"
          style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }}
        >
          <div className="bbox-label">
            {obs.class_name} ({Math.round(obs.depth)})
          </div>
        </div>
      );
    });
  };

  const renderRadarBlips = () => {
    const frameW = 640;
    return obstacles.map((obs, idx) => {
      const normalizedDepth = Math.max(0, Math.min(1, obs.depth / 2000));
      // In radar, bottom is close (100%), top is far (0%)
      const yPos = 100 - (normalizedDepth * 100);
      
      const normalizedX = (obs.center_x / frameW) - 0.5; // -0.5 to 0.5
      const xPos = 50 + (normalizedX * 100);

      return (
        <div 
          key={idx}
          className="blip"
          style={{ left: `${xPos}%`, bottom: `${yPos}%` }}
        />
      );
    });
  };

  const getStatusMessage = () => {
    if (emergency) return { msg: "EMERGENCY STOP", color: "#ef4444" };
    if (obstacles.length > 0) return { msg: `OBSTACLE ${obstacles[0].position.toUpperCase()}`, color: "#f59e0b" };
    return { msg: "PATH CLEAR", color: "#10b981" };
  };

  const status = getStatusMessage();

  return (
    <div className="dashboard">
      {/* Header */}
      <header className="glass-panel">
        <div className="logo-area">
          <div className={`pulse-dot ${connected ? 'connected' : ''}`}></div>
          <h1>AI Vision <span>Navigator</span></h1>
        </div>
        <div className="system-vitals">
          <div className="vital"><span className="label">FPS</span><span className="val">{metrics.fps || '--'}</span></div>
          <div className="vital"><span className="label">LATENCY</span><span className="val">{metrics.latency || '--'}</span>ms</div>
          <div className="vital"><span className="label">BATTERY</span><span className="val">85%</span></div>
        </div>
      </header>

      {/* Main Content */}
      <main>
        {/* Camera View */}
        <section className="camera-section glass-panel">
          <div className="panel-header">Live Feed (ESP32-CAM)</div>
          <div className="camera-container">
            {frame ? <img id="video-feed" src={frame} alt="Live stream" /> : <div className="waiting-text">Waiting for camera stream...</div>}
            {renderBoundingBoxes()}
          </div>
        </section>

        {/* Sidebar */}
        <aside className="sidebar">
          {/* Spatial Radar */}
          <div className="glass-panel radar-panel">
            <div className="panel-header">Spatial Map</div>
            <div className="radar-container">
              <div className="radar-circle"></div>
              <div className="radar-circle inner"></div>
              <div className="radar-sweep"></div>
              <div id="radar-blips">
                {renderRadarBlips()}
              </div>
            </div>
          </div>

          {/* Voice Command Log */}
          <div className="glass-panel voice-panel">
            <div className="panel-header">Voice Commands (Vosk)</div>
            <div className="voice-log">
              {logs.map((log) => (
                <div key={log.id} className={`log-entry ${log.type}`}>
                  {log.text}
                </div>
              ))}
              <div ref={logsEndRef} />
            </div>
          </div>

          {/* Status Indicator */}
          <div className={`glass-panel status-panel ${emergency ? 'emergency' : ''}`}>
            <div className="panel-header">Status</div>
            <div className="status-msg" style={{ color: emergency ? undefined : status.color }}>
              {status.msg}
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
