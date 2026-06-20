const WebSocket = require('ws');
const sqlite3 = require('sqlite3').verbose();
const path = require('path');

// Port 8080 for UI, 8081 for AI
const wssUI = new WebSocket.Server({ port: 8080 });
const wssAI = new WebSocket.Server({ port: 8081 });

// Initialize Database
const dbPath = path.join(__dirname, '..', 'database', 'navigation_log.sqlite');
const fs = require('fs');
if (!fs.existsSync(path.dirname(dbPath))) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
}

const db = new sqlite3.Database(dbPath, (err) => {
    if (err) console.error("Database connection error:", err);
    else console.log("Connected to SQLite local database.");
});

db.serialize(() => {
    db.run("CREATE TABLE IF NOT EXISTS detections (id INTEGER PRIMARY KEY, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, class TEXT, distance REAL, position TEXT)");
    db.run("CREATE TABLE IF NOT EXISTS voice_commands (id INTEGER PRIMARY KEY, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, command TEXT)");
    db.run("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, type TEXT, details TEXT)");
});

// Broadcast helper for UI
function broadcastToUI(data) {
    wssUI.clients.forEach(client => {
        if (client.readyState === WebSocket.OPEN) {
            client.send(JSON.stringify(data));
        }
    });
}

// Logic Engine Variables
let lastSpokenTime = { obstacle: 0, system: 0 };
let lastDistance = 0;
let isEmergency = false;

wssAI.on('connection', (ws) => {
    console.log("Python AI Connected via WebSocket");

    ws.on('message', (message) => {
        try {
            const data = JSON.parse(message);
            
            // 1. Pass through MJPEG frame to UI
            if (data.type === 'frame') {
                broadcastToUI({ type: 'frame', image: data.image });
            }
            // 2. Handle Obstacles
            else if (data.type === 'obstacles') {
                broadcastToUI({ type: 'obstacles', obstacles: data.obstacles });
                
                if (data.obstacles.length > 0) {
                    const closest = data.obstacles[0];
                    // Log detection
                    db.run("INSERT INTO detections (class, distance, position) VALUES (?, ?, ?)", 
                        [closest.class_name, closest.depth, closest.position]);
                    
                    // Simple Voice Logic Engine for Backend
                    const now = Date.now();
                    // If very close (high relative depth) -> Emergency
                    if (closest.depth > 1200 && !isEmergency) {
                        isEmergency = true;
                        broadcastToUI({ type: 'event', level: 'emergency', msg: 'Emergency Stop Activated!' });
                        ws.send(JSON.stringify({ type: 'tts', text: 'Emergency Stop! Obstacle immediately ahead.' }));
                        db.run("INSERT INTO events (type, details) VALUES ('EMERGENCY', 'Obstacle distance breach')");
                        
                        setTimeout(() => { isEmergency = false; }, 5000); // Cooldown
                    } 
                    else if (closest.depth > 600 && now - lastSpokenTime.obstacle > 3000) {
                        ws.send(JSON.stringify({ type: 'tts', text: `Obstacle ${closest.position}` }));
                        lastSpokenTime.obstacle = now;
                    }
                }
            }
            // 3. Handle Voice Commands (STT)
            else if (data.type === 'stt') {
                const text = data.text.toLowerCase();
                broadcastToUI({ type: 'stt', text: text });
                db.run("INSERT INTO voice_commands (command) VALUES (?)", [text]);

                if (text.includes("emergency stop") || text.includes("help")) {
                    isEmergency = true;
                    broadcastToUI({ type: 'event', level: 'emergency', msg: 'Emergency Mode triggered by Voice' });
                    ws.send(JSON.stringify({ type: 'tts', text: 'Emergency mode active. Alarm sounding.' }));
                    setTimeout(() => { isEmergency = false; }, 5000);
                } else if (text.includes("system status")) {
                    ws.send(JSON.stringify({ type: 'tts', text: 'System online. Battery 80%. AI vision active.' }));
                }
            }
            // 4. Handle System metrics
            else if (data.type === 'metrics') {
                broadcastToUI({ type: 'metrics', latency: data.latency, fps: data.fps });
            }

        } catch (e) {
            console.error("Error parsing AI message:", e);
        }
    });

    ws.on('close', () => console.log("AI Disconnected"));
});

wssUI.on('connection', (ws) => {
    console.log("UI Dashboard Connected via WebSocket");
    
    ws.on('message', (message) => {
        try {
            const data = JSON.parse(message);
            // Pass UI commands to AI (e.g. settings changes)
            wssAI.clients.forEach(client => {
                if (client.readyState === WebSocket.OPEN) {
                    client.send(JSON.stringify(data));
                }
            });
        } catch (e) {
            console.error(e);
        }
    });
});

console.log("Node.js Backend initialized.");
