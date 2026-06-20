/* ==========================================================================
   Surdas Dashboard JavaScript - Reactivity, Telemetry, and Web TTS
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
    // API Endpoints
    const SETTINGS_API = "/api/settings";
    const TELEMETRY_API = "/api/telemetry";

    // Speech Synthesis State
    let synth = window.speechSynthesis;
    let voices = [];
    let lastSpokenText = "";
    let lastSpokenTime = 0;
    const SPEECH_COOLDOWN = 3000; // milliseconds between repeating identical voice alerts

    // Query DOM Elements
    const statusBadge = document.getElementById("statusBadge");
    const statusText = document.getElementById("statusText");
    const streamFpsBadge = document.getElementById("streamFpsBadge");
    const videoFeed = document.getElementById("videoFeed");
    const videoContainer = document.getElementById("videoContainer");
    const alertOverlay = document.getElementById("alertOverlay");
    const overlayAlertMessage = document.getElementById("overlayAlertMessage");
    
    // Command Banner
    const commandBanner = document.getElementById("commandBanner");
    const commandIcon = document.getElementById("commandIcon");
    const currentCommandText = document.getElementById("currentCommandText");

    // Metrics Values
    const valStatus = document.getElementById("valStatus");
    const valFps = document.getElementById("valFps");
    const valLatency = document.getElementById("valLatency");
    const valThreats = document.getElementById("valThreats");

    // Detections List
    const detectionsList = document.getElementById("detectionsList");
    const noDetections = document.getElementById("noDetections");

    // Log History
    const logsTableBody = document.getElementById("logsTableBody");
    const btnClearLogs = document.getElementById("btnClearLogs");

    // Settings Panel Inputs
    const inputUrl = document.getElementById("inputUrl");
    const btnUpdateUrl = document.getElementById("btnUpdateUrl");
    const toggleAi = document.getElementById("toggleAi");
    const sliderConf = document.getElementById("sliderConf");
    const valConf = document.getElementById("valConf");
    const sliderSafety = document.getElementById("sliderSafety");
    const valSafety = document.getElementById("valSafety");

    // Voice Panel Elements
    const toggleSpeech = document.getElementById("toggleSpeech");
    const voiceSelect = document.getElementById("voiceSelect");
    const speechRate = document.getElementById("speechRate");
    const speechVolume = document.getElementById("speechVolume");

    // Contrast Adjuster & Control Buttons
    const contrastSlider = document.getElementById("contrastSlider");
    const btnSnapshot = document.getElementById("btnSnapshot");
    const btnTogglePlay = document.getElementById("btnTogglePlay");
    const btnFullscreen = document.getElementById("btnFullscreen");
    const playPauseIcon = document.getElementById("playPauseIcon");
    const playPauseText = document.getElementById("playPauseText");

    // Stream playback state
    let isStreamPlaying = true;
    const originalStreamSrc = videoFeed.src;

    // Load voices for Web Speech Synthesis
    function populateVoiceList() {
        if (!synth) return;
        voices = synth.getVoices();
        
        const selectedVoiceURI = voiceSelect.value;
        voiceSelect.innerHTML = "";
        
        // Filter or default list
        voices.forEach((voice) => {
            const option = document.createElement("option");
            option.textContent = `${voice.name} (${voice.lang})`;
            option.value = voice.voiceURI;
            
            // Prefer English voices as default for navigation instructions
            if (voice.lang.includes("en-") && !selectedVoiceURI) {
                option.selected = true;
            }
            voiceSelect.appendChild(option);
        });

        if (selectedVoiceURI) {
            voiceSelect.value = selectedVoiceURI;
        }
    }

    populateVoiceList();
    if (synth && synth.onvoiceschanged !== undefined) {
        synth.onvoiceschanged = populateVoiceList;
    }

    // Speak Instruction Function
    function speakText(text) {
        if (!synth || !toggleSpeech.checked) return;
        
        // Remove helper labels for cleaner voice delivery
        let cleanText = text.replace("CMD: ", "")
                            .replace("Caution: ", "")
                            .replace("STOP!", "Stop!");

        const now = Date.now();
        // Prevent speech spamming (cooldown) if repeating identical instruction
        if (cleanText === lastSpokenText && (now - lastSpokenTime < SPEECH_COOLDOWN)) {
            return;
        }

        // Cancel previous speaking to announce the new warning instantly
        synth.cancel();

        const utterance = new SpeechSynthesisUtterance(cleanText);
        
        // Configure voice selection
        const selectedVoice = voices.find(v => v.voiceURI === voiceSelect.value);
        if (selectedVoice) {
            utterance.voice = selectedVoice;
        }
        
        utterance.rate = parseFloat(speechRate.value);
        utterance.volume = parseFloat(speechVolume.value);
        
        synth.speak(utterance);
        
        lastSpokenText = cleanText;
        lastSpokenTime = now;
    }

    // Load settings from Backend on startup
    async function loadSettings() {
        try {
            const response = await fetch(SETTINGS_API);
            if (response.ok) {
                const settings = await response.json();
                
                inputUrl.value = settings.stream_url;
                toggleAi.checked = settings.enable_ai;
                
                // Confidence Slider values
                const confVal = Math.round(settings.conf_threshold * 100);
                sliderConf.value = confVal;
                valConf.textContent = `${confVal}%`;
                
                // Safety Distance values
                const safetyVal = Math.round(settings.safety_distance * 10);
                sliderSafety.value = safetyVal;
                valSafety.textContent = `${settings.safety_distance} m`;
            }
        } catch (error) {
            console.error("Error loading configuration settings:", error);
        }
    }

    // Save settings helper
    async function saveSettings(payload) {
        try {
            const response = await fetch(SETTINGS_API, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(payload)
            });
            if (!response.ok) {
                console.error("Failed to save settings:", response.statusText);
            }
        } catch (error) {
            console.error("Error pushing configuration updates:", error);
        }
    }

    // Bind Configuration Panel Event Listeners
    btnUpdateUrl.addEventListener("click", () => {
        saveSettings({ stream_url: inputUrl.value });
        // Reload stream source if it is changed
        if (isStreamPlaying) {
            videoFeed.src = originalStreamSrc + "?cb=" + Date.now();
        }
    });



    toggleAi.addEventListener("change", () => {
        saveSettings({ enable_ai: toggleAi.checked });
    });

    sliderConf.addEventListener("input", () => {
        const pct = sliderConf.value;
        valConf.textContent = `${pct}%`;
    });
    
    sliderConf.addEventListener("change", () => {
        saveSettings({ conf_threshold: parseFloat(sliderConf.value) / 100 });
    });

    sliderSafety.addEventListener("input", () => {
        const val = (parseFloat(sliderSafety.value) / 10).toFixed(1);
        valSafety.textContent = `${val} m`;
    });

    sliderSafety.addEventListener("change", () => {
        saveSettings({ safety_distance: parseFloat(sliderSafety.value) / 10 });
    });

    // Telemetry Polling Loop
    async function pollTelemetry() {
        try {
            const response = await fetch(TELEMETRY_API);
            if (!response.ok) throw new Error("Server error fetching telemetry");
            const data = await response.json();

            updateStatusBadge(data.status);
            updateMetrics(data);
            updateCommandBanner(data.current_command);
            updateDetectionsList(data.detections);
            updateLogsTable(data.logs);

        } catch (error) {
            console.error("Error querying server telemetry:", error);
            updateStatusBadge("Disconnected");
        }
    }

    // Render Connection Badges
    function updateStatusBadge(status) {
        statusBadge.className = "status-badge pulsing";
        
        if (status === "Connected") {
            statusBadge.classList.add("connected");
            statusText.textContent = "ESP32 CAM ACTIVE";
            valStatus.textContent = "ESP32 Camera";
        } else if (status === "Connecting") {
            statusBadge.classList.add("webcam");
            statusText.textContent = "CONNECTING...";
            valStatus.textContent = "Connecting...";
        } else {
            statusBadge.classList.add("disconnected");
            statusText.textContent = "SYSTEM OFFLINE";
            valStatus.textContent = "Disconnected";
        }
    }

    // Render Metrics Cards
    function updateMetrics(data) {
        streamFpsBadge.textContent = `${data.fps} FPS`;
        valFps.textContent = data.fps;
        valLatency.textContent = `${data.latency_ms} ms`;
        valThreats.textContent = data.detections.length;
    }

    // Render warning alert screen overlays
    function updateCommandBanner(command) {
        // Reset banners
        commandBanner.className = "command-banner";
        commandIcon.className = "fa-solid";
        
        let hasThreat = false;
        
        if (command.includes("STOP")) {
            commandBanner.classList.add("danger");
            commandIcon.classList.add("fa-triangle-exclamation");
            currentCommandText.textContent = command;
            
            // Activate screen-wide blinking overlay warning
            alertOverlay.classList.add("active");
            overlayAlertMessage.textContent = command;
            hasThreat = true;
        } else if (command.includes("Caution") || command.includes("MOVE")) {
            commandBanner.classList.add("warning");
            commandIcon.classList.add("fa-circle-exclamation");
            currentCommandText.textContent = command;
            alertOverlay.classList.remove("active");
            hasThreat = true;
        } else {
            // Default "Path Clear"
            commandIcon.classList.add("fa-circle-check");
            currentCommandText.textContent = "PATH CLEAR";
            alertOverlay.classList.remove("active");
        }

        // Trigger voice guide announcement if caution or stop is issued
        if (hasThreat) {
            speakText(command);
        } else {
            // If path is clear, announce only once when returning to safe state
            if (lastSpokenText && lastSpokenText !== "Path Clear") {
                speakText("Path Clear");
            }
        }
    }

    // Render Threat Proximity Progress Bars
    function updateDetectionsList(detections) {
        detectionsList.innerHTML = "";
        
        if (!detections || detections.length === 0) {
            noDetections.style.display = "flex";
            return;
        }
        
        noDetections.style.display = "none";
        
        // Sort: closest threat first
        detections.sort((a, b) => a.distance - b.distance);
        
        detections.forEach((item) => {
            const row = document.createElement("div");
            row.className = "detection-row";
            
            // Distance categorization classes
            let distClass = "safe";
            const safetyVal = parseFloat(sliderSafety.value) / 10;
            
            if (item.distance <= safetyVal) {
                distClass = "danger";
            } else if (item.distance <= safetyVal * 2.0) {
                distClass = "caution";
            }
            
            // Map distance value into percentage bar (maximum 4.0 meters scale)
            const percentWidth = Math.min(100, Math.max(5, (item.distance / 4.0) * 100));

            row.innerHTML = `
                <div class="detection-meta">
                    <span class="detection-name"><i class="fa-solid fa-cube"></i> ${item.class}</span>
                    <span class="detection-dist ${distClass}">${item.distance.toFixed(2)} meters</span>
                </div>
                <div class="progress-track">
                    <div class="progress-bar ${distClass}" style="width: ${percentWidth}%"></div>
                </div>
                <div class="detection-details-text">
                    <span>Angle: <strong>${item.direction}</strong></span>
                    <span>Confidence: <strong>${Math.round(item.confidence * 100)}%</strong></span>
                </div>
            `;
            detectionsList.appendChild(row);
        });
    }

    // Render historical logs table
    function updateLogsTable(logs) {
        if (!logs || logs.length === 0) {
            logsTableBody.innerHTML = `
                <tr class="empty-row">
                    <td colspan="5">Listening for camera feed warnings...</td>
                </tr>
            `;
            return;
        }

        logsTableBody.innerHTML = "";
        logs.forEach((log) => {
            const tr = document.createElement("tr");
            
            let cmdClass = "tbl-move";
            if (log.command.includes("STOP")) {
                cmdClass = "tbl-stop";
            } else if (log.command.includes("Caution")) {
                cmdClass = "tbl-caution";
            }

            tr.innerHTML = `
                <td>${log.timestamp}</td>
                <td><strong>${log.class}</strong></td>
                <td>${log.distance.toFixed(2)} m</td>
                <td><span class="tbl-dir">${log.direction}</span></td>
                <td><span class="tbl-cmd ${cmdClass}">${log.command}</span></td>
            `;
            logsTableBody.appendChild(tr);
        });
    }

    // Clear logs front-end UI
    btnClearLogs.addEventListener("click", () => {
        logsTableBody.innerHTML = `
            <tr class="empty-row">
                <td colspan="5">History cleared. Waiting for warnings...</td>
            </tr>
        `;
    });

    // Contrast Filter Adjustments
    contrastSlider.addEventListener("input", () => {
        const val = contrastSlider.value;
        videoFeed.style.filter = `contrast(${val}%)`;
    });

    // Take snapshot download
    btnSnapshot.addEventListener("click", () => {
        window.open("/api/snapshot", "_blank");
    });

    // Video Feed Play/Pause Toggle
    btnTogglePlay.addEventListener("click", () => {
        if (isStreamPlaying) {
            // Stop streaming route
            videoFeed.src = "";
            
            playPauseIcon.className = "fa-solid fa-play";
            playPauseText.textContent = "Resume";
            isStreamPlaying = false;
        } else {
            // Re-trigger stream routing
            videoFeed.src = originalStreamSrc + "?cb=" + Date.now();
            
            playPauseIcon.className = "fa-solid fa-pause";
            playPauseText.textContent = "Pause";
            isStreamPlaying = true;
        }
    });

    // Toggle container fullscreen
    btnFullscreen.addEventListener("click", () => {
        if (!document.fullscreenElement) {
            videoContainer.requestFullscreen().catch(err => {
                console.error(`Error going fullscreen: ${err.message}`);
            });
        } else {
            document.exitFullscreen();
        }
    });

    // Startup Init calls
    loadSettings();
    setInterval(pollTelemetry, 250); // query server stats 4 times per second
});
