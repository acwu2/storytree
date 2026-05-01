// ===== State Management =====
const state = {
    storyName: null,
    characters: [],
    checkpoints: [],
    selectedCharacter: null,
    selectedCheckpoint: 0,
    apiKey: null,
    isLoading: false,
    activeTab: 'chat',
    // Simulation state
    simulationKey: null,
    simulationRunning: false,
    simulationComplete: false,
    // Story Tree state
    treeBatchId: null,
    treeSimulations: [],
    treeGenerating: false,
    treeComplete: false,
    treeAnalysis: null,
    treeSimulationResults: [],
};

// ===== DOM Elements =====
const elements = {
    // Sidebar
    apiKeySection: document.getElementById('api-key-section'),
    openaiApiKeyInput: document.getElementById('openai-api-key'),
    anthropicApiKeyInput: document.getElementById('anthropic-api-key'),
    googleApiKeyInput: document.getElementById('google-api-key'),
    // Legacy compat
    apiKeyInput: document.getElementById('openai-api-key'),
    storySelect: document.getElementById('story-select'),
    loadStoryBtn: document.getElementById('load-story-btn'),
    reparseBtn: document.getElementById('reparse-btn'),
    modelInput: document.getElementById('model'),
    temperatureSlider: document.getElementById('temperature'),
    tempValue: document.getElementById('temp-value'),
    wordsPerCheckpoint: document.getElementById('words-per-checkpoint'),
    storyControls: document.getElementById('story-controls'),
    characterSelect: document.getElementById('character-select'),
    characterSelectGroup: document.getElementById('character-select-group'),
    checkpointSlider: document.getElementById('checkpoint-slider'),
    checkpointValue: document.getElementById('checkpoint-value'),
    clearHistoryBtn: document.getElementById('clear-history-btn'),
    
    // Chat controls
    chatControls: document.getElementById('chat-controls'),
    
    // Simulation controls
    simulationControls: document.getElementById('simulation-controls'),
    maxTurnsInput: document.getElementById('max-turns'),
    startSimulationBtn: document.getElementById('start-simulation-btn'),
    stopSimulationBtn: document.getElementById('stop-simulation-btn'),
    resetSimulationBtn: document.getElementById('reset-simulation-btn'),
    
    // Tree controls
    treeControls: document.getElementById('tree-controls'),
    numSimulationsInput: document.getElementById('num-simulations'),
    treeMaxTurnsInput: document.getElementById('tree-max-turns'),
    generateTreeBtn: document.getElementById('generate-tree-btn'),
    resetTreeBtn: document.getElementById('reset-tree-btn'),
    
    // Tab bar
    tabBar: document.getElementById('tab-bar'),
    tabBtns: document.querySelectorAll('.tab-btn'),
    
    // Main Content
    welcomeState: document.getElementById('welcome-state'),
    chatInterface: document.getElementById('chat-interface'),
    simulationInterface: document.getElementById('simulation-interface'),
    checkpointBanner: document.getElementById('checkpoint-banner'),
    currentCheckpoint: document.getElementById('current-checkpoint'),
    checkpointSummary: document.getElementById('checkpoint-summary'),
    messagesContainer: document.getElementById('messages-container'),
    messages: document.getElementById('messages'),
    chatInput: document.getElementById('chat-input'),
    sendBtn: document.getElementById('send-btn'),
    
    // Simulation elements
    simCheckpoint: document.getElementById('sim-checkpoint'),
    simStatusValue: document.getElementById('sim-status-value'),
    turnCounter: document.getElementById('turn-counter'),
    storyOutputContainer: document.getElementById('story-output-container'),
    storyOutput: document.getElementById('story-output'),
    
    // Tree elements
    treeInterface: document.getElementById('tree-interface'),
    treeCheckpoint: document.getElementById('tree-checkpoint'),
    treeStatusValue: document.getElementById('tree-status-value'),
    branchCounter: document.getElementById('branch-counter'),
    treeProgressPanel: document.getElementById('tree-progress-panel'),
    progressSummary: document.getElementById('progress-summary'),
    branchProgressGrid: document.getElementById('branch-progress-grid'),
    treeContainer: document.getElementById('tree-container'),
    treeVisualization: document.getElementById('tree-visualization'),
    branchDetailPanel: document.getElementById('branch-detail-panel'),
    detailBranchTitle: document.getElementById('detail-branch-title'),
    detailContent: document.getElementById('detail-content'),
    closeDetailBtn: document.getElementById('close-detail-btn'),
    
    // Overlays
    loadingOverlay: document.getElementById('loading-overlay'),
    loadingText: document.getElementById('loading-text'),
    toastContainer: document.getElementById('toast-container')
};

// ===== Utility Functions =====
function showLoading(text = 'Loading...') {
    elements.loadingText.textContent = text;
    elements.loadingOverlay.style.display = 'flex';
    state.isLoading = true;
}

function hideLoading() {
    elements.loadingOverlay.style.display = 'none';
    state.isLoading = false;
}

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    elements.toastContainer.appendChild(toast);
    
    setTimeout(() => {
        toast.style.animation = 'slideIn 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

function detectProvider(model) {
    if (model && model.startsWith('claude')) return 'anthropic';
    if (model && model.startsWith('gemini')) return 'google';
    return 'openai';
}

function getApiKey() {
    const model = getEffectiveModel();
    const provider = detectProvider(model);

    // Check if this provider's key is set via env
    if (provider === 'openai' && document.body.dataset.hasOpenaiKey === 'true') {
        return null; // backend will use env var
    }
    if (provider === 'anthropic' && document.body.dataset.hasAnthropicKey === 'true') {
        return null;
    }
    if (provider === 'google' && document.body.dataset.hasGoogleKey === 'true') {
        return null;
    }

    // Otherwise, read from the matching input field
    if (provider === 'anthropic') {
        return (elements.anthropicApiKeyInput && elements.anthropicApiKeyInput.value) || null;
    }
    if (provider === 'google') {
        return (elements.googleApiKeyInput && elements.googleApiKeyInput.value) || null;
    }
    return (elements.openaiApiKeyInput && elements.openaiApiKeyInput.value) || null;
}

function hasApiKeyForCurrentModel() {
    const model = getEffectiveModel();
    const provider = detectProvider(model);
    if (provider === 'openai') {
        return document.body.dataset.hasOpenaiKey === 'true' ||
               !!(elements.openaiApiKeyInput && elements.openaiApiKeyInput.value);
    }
    if (provider === 'google') {
        return document.body.dataset.hasGoogleKey === 'true' ||
               !!(elements.googleApiKeyInput && elements.googleApiKeyInput.value);
    }
    return document.body.dataset.hasAnthropicKey === 'true' ||
           !!(elements.anthropicApiKeyInput && elements.anthropicApiKeyInput.value);
}

function getEffectiveModel() {
    return (elements.modelInput.value || '').trim();
}

function getSettings() {
    return {
        model: getEffectiveModel(),
        temperature: parseFloat(elements.temperatureSlider.value),
        words_per_checkpoint: parseInt(elements.wordsPerCheckpoint.value)
    };
}

// ===== Tab Management =====
function switchTab(tabName) {
    state.activeTab = tabName;
    
    // Update tab buttons
    elements.tabBtns.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === tabName);
    });
    
    // Update tab content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.style.display = content.dataset.tab === tabName ? 'flex' : 'none';
    });
    
    // Update sidebar controls
    elements.characterSelectGroup.style.display = tabName === 'chat' ? 'block' : 'none';
    elements.chatControls.style.display = tabName === 'chat' ? 'block' : 'none';
    elements.simulationControls.style.display = tabName === 'simulation' ? 'block' : 'none';
    elements.treeControls.style.display = tabName === 'tree' ? 'block' : 'none';
    
    // Update checkpoint displays
    if (tabName === 'simulation') {
        elements.simCheckpoint.textContent = state.selectedCheckpoint;
    } else if (tabName === 'tree') {
        elements.treeCheckpoint.textContent = state.selectedCheckpoint;
    }
}

// ===== API Functions =====
async function loadStory(forceReparse = false) {
    const storyName = elements.storySelect.value;
    const apiKey = getApiKey();
    
    if (!storyName) {
        showToast('Please select a story', 'error');
        return;
    }
    
    // Only require API key if not using environment variable
    if (!apiKey && !hasApiKeyForCurrentModel()) {
        const provider = detectProvider(getEffectiveModel());
        showToast(`Please enter your ${provider === 'anthropic' ? 'Anthropic' : provider === 'google' ? 'Google' : 'OpenAI'} API key`, 'error');
        return;
    }
    
    const settings = getSettings();
    
    showLoading(forceReparse ? 'Parsing story...' : 'Loading story...');
    
    try {
        const response = await fetch('/api/load-story', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                story_name: storyName,
                api_key: apiKey,
                force_reparse: forceReparse,
                ...settings
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to load story');
        }
        
        // Update state
        state.storyName = storyName;
        state.characters = data.characters;
        state.checkpoints = data.checkpoints;
        state.selectedCheckpoint = 0;
        state.simulationKey = null;
        state.simulationRunning = false;
        state.simulationComplete = false;
        
        // Update UI
        updateCharacterSelect();
        updateCheckpointSlider();
        showChatInterface();
        
        showToast(data.from_cache ? 'Loaded from cache!' : 'Story parsed and loaded!', 'success');
        
        // Load initial checkpoint info
        if (state.characters.length > 0) {
            state.selectedCharacter = state.characters[0].id;
            elements.characterSelect.value = state.selectedCharacter;
            await loadCheckpointInfo();
        }
        
    } catch (error) {
        showToast(error.message, 'error');
    } finally {
        hideLoading();
    }
}

async function loadCheckpointInfo() {
    if (!state.storyName || !state.selectedCharacter) return;
    
    try {
        const response = await fetch('/api/checkpoint-info', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                story_name: state.storyName,
                checkpoint_index: state.selectedCheckpoint,
                character_id: state.selectedCharacter
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to load checkpoint');
        }
        
        // Update UI
        elements.currentCheckpoint.textContent = data.index;
        elements.checkpointSummary.textContent = data.summary;
        elements.simCheckpoint.textContent = data.index;
        
        // Update messages
        renderMessages(data.history);
        
    } catch (error) {
        console.error('Error loading checkpoint info:', error);
    }
}

async function sendMessage() {
    const message = elements.chatInput.value.trim();
    const apiKey = getApiKey();
    
    if (!message || !state.storyName || !state.selectedCharacter) return;
    
    const settings = getSettings();
    
    // Disable input
    elements.chatInput.disabled = true;
    elements.sendBtn.disabled = true;
    elements.chatInput.value = '';
    
    // Add user message immediately
    addMessage(message, 'inner-voice');
    
    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                story_name: state.storyName,
                character_id: state.selectedCharacter,
                checkpoint_index: state.selectedCheckpoint,
                message: message,
                api_key: apiKey,
                ...settings
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to send message');
        }
        
        // Add character response
        addMessage(data.response, 'character', data.character_name);
        
    } catch (error) {
        showToast(error.message, 'error');
        // Remove the user message that was added
        elements.messages.lastChild?.remove();
    } finally {
        elements.chatInput.disabled = false;
        elements.sendBtn.disabled = false;
        elements.chatInput.focus();
    }
}

async function clearHistory() {
    if (!state.storyName || !state.selectedCharacter) return;
    
    try {
        await fetch('/api/clear-history', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                story_name: state.storyName,
                character_id: state.selectedCharacter,
                checkpoint_index: state.selectedCheckpoint
            })
        });
        
        elements.messages.innerHTML = '';
        showToast('Conversation cleared', 'info');
        
    } catch (error) {
        showToast('Failed to clear history', 'error');
    }
}

// ===== Simulation Functions =====
async function startSimulation() {
    const apiKey = getApiKey();
    const settings = getSettings();
    
    if (!state.storyName) {
        showToast('Please load a story first', 'error');
        return;
    }
    
    if (!apiKey && !hasApiKeyForCurrentModel()) {
        const provider = detectProvider(elements.modelInput.value);
        showToast(`Please enter your ${provider === 'anthropic' ? 'Anthropic' : provider === 'google' ? 'Google' : 'OpenAI'} API key`, 'error');
        return;
    }
    
    const maxTurns = parseInt(elements.maxTurnsInput.value);
    
    showLoading('Starting simulation...');
    
    try {
        const response = await fetch('/api/simulation/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                story_name: state.storyName,
                checkpoint_index: state.selectedCheckpoint,
                api_key: apiKey,
                max_turns: maxTurns,
                model: settings.model,
                temperature: 0.7
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to start simulation');
        }
        
        state.simulationKey = data.simulation_key;
        state.simulationRunning = true;
        state.simulationComplete = false;
        
        // Update UI
        updateSimulationUI(data.state, data.checkpoint_summary);
        showToast('Simulation started! Running automatically...', 'success');
        hideLoading();
        
        // Auto-run the simulation for all turns
        await runSimulationAutomatically();
        
    } catch (error) {
        showToast(error.message, 'error');
        hideLoading();
    }
}

async function runSimulationAutomatically() {
    const DELAY_BETWEEN_TURNS = 100; // 300ms delay between API calls
    
    while (state.simulationRunning && !state.simulationComplete) {
        // Show processing state but keep button enabled for pause functionality
        elements.stopSimulationBtn.innerHTML = 'Pause';
        elements.simStatusValue.textContent = 'Running';
        
        try {
            const response = await fetch('/api/simulation/step', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    simulation_key: state.simulationKey
                })
            });
            
            const data = await response.json();
            
            if (!response.ok) {
                throw new Error(data.error || 'Failed to run step');
            }
            
            if (data.segment) {
                appendStorySegment(data.segment);
            }
            
            elements.turnCounter.textContent = `Turn ${data.state.turn_count}`;
            
            if (data.is_complete) {
                state.simulationComplete = true;
                state.simulationRunning = false;
                elements.simStatusValue.textContent = 'Complete';
                elements.simStatusValue.classList.add('complete');
                elements.stopSimulationBtn.style.display = 'none';
                showToast('Simulation complete!', 'success');
                break;
            }
            
            // Small delay between turns for API rate limiting
            await new Promise(resolve => setTimeout(resolve, DELAY_BETWEEN_TURNS));
            
        } catch (error) {
            showToast(error.message, 'error');
            state.simulationRunning = false;
            break;
        }
    }
    
    // Update button if simulation was paused but not complete
    if (!state.simulationComplete && !state.simulationRunning) {
        elements.stopSimulationBtn.disabled = false;
        elements.stopSimulationBtn.innerHTML = 'Resume';
        elements.simStatusValue.textContent = 'Paused';
    }
}

function stopSimulation() {
    // Stop the auto-running simulation
    state.simulationRunning = false;
    elements.stopSimulationBtn.innerHTML = '<span class="btn-icon">▶️</span> Resume';
    elements.simStatusValue.textContent = 'Paused';
    showToast('Simulation paused', 'info');
}

async function resumeSimulation() {
    if (!state.simulationKey || state.simulationComplete) {
        return;
    }
    
    state.simulationRunning = true;
    elements.simStatusValue.textContent = 'Running';
    elements.stopSimulationBtn.innerHTML = 'Pause';
    
    await runSimulationAutomatically();
}

function toggleSimulation() {
    if (state.simulationRunning) {
        stopSimulation();
    } else if (!state.simulationComplete) {
        resumeSimulation();
    }
}

async function resetSimulation() {
    // Stop any running simulation first
    state.simulationRunning = false;
    
    if (state.simulationKey) {
        try {
            await fetch('/api/simulation/reset', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    simulation_key: state.simulationKey
                })
            });
        } catch (e) {
            // Ignore reset errors
        }
    }
    
    state.simulationKey = null;
    state.simulationComplete = false;
    _currentTurnNumber = 0;
    
    // Reset UI
    elements.storyOutput.innerHTML = `
        <div class="simulation-placeholder">
            <h3>Ready to Simulate</h3>
            <p>Click "Start Simulation" to watch the characters continue the story from this checkpoint.</p>
        </div>
    `;
    
    elements.simStatusValue.textContent = 'Ready';
    elements.simStatusValue.classList.remove('complete');
    elements.turnCounter.textContent = '';
    
    elements.startSimulationBtn.style.display = 'block';
    elements.stopSimulationBtn.style.display = 'none';
    elements.stopSimulationBtn.disabled = false;
    elements.resetSimulationBtn.style.display = 'none';
    
    showToast('Simulation reset', 'info');
}

function updateSimulationUI(stateData, checkpointSummary) {
    // Reset turn counter
    _currentTurnNumber = 0;
    
    // Clear placeholder and show controls
    elements.storyOutput.innerHTML = '';
    
    // Add checkpoint context
    const contextDiv = document.createElement('div');
    contextDiv.className = 'story-context';
    contextDiv.innerHTML = `
        <div class="context-label">Starting from Checkpoint ${state.selectedCheckpoint}</div>
        <div class="context-summary">${checkpointSummary}</div>
    `;
    elements.storyOutput.appendChild(contextDiv);
    
    // Update status
    elements.simStatusValue.textContent = 'Running';
    elements.turnCounter.textContent = `Turn ${stateData.turn_count}`;
    
    // Show pause/reset buttons
    elements.startSimulationBtn.style.display = 'none';
    elements.stopSimulationBtn.style.display = 'block';
    elements.stopSimulationBtn.innerHTML = 'Pause';
    elements.resetSimulationBtn.style.display = 'block';
    
    // Render any initial segments
    if (stateData.story_segments) {
        stateData.story_segments.forEach(seg => appendStorySegment(seg));
    }
}

function formatNarrative(text) {
    // Convert escaped text with newlines into paragraph HTML
    const escaped = escapeHtml(text);
    const paragraphs = escaped.split(/\n\s*\n/);
    if (paragraphs.length > 1) {
        return paragraphs
            .map(p => p.trim())
            .filter(p => p.length > 0)
            .map(p => `<p>${p.replace(/\n/g, '<br>')}</p>`)
            .join('');
    }
    // Single block — still honour single newlines
    return `<p>${escaped.replace(/\n/g, '<br>')}</p>`;
}

// Track turn number for display
let _currentTurnNumber = 0;

// Map action labels to display-friendly names and icons
const ACTION_DISPLAY = {
    talk:    { icon: '💬', name: 'Talk' },
    travel:  { icon: '🚶', name: 'Travel' },
    act:     { icon: '⚡', name: 'Act' },
    reflect: { icon: '💭', name: 'Reflect' },
    event:   { icon: '🌍', name: 'Event' },
    scene:   { icon: '🎬', name: 'Scene' },
    end:     { icon: '🔚', name: 'End' },
};

function appendStorySegment(segment) {
    _currentTurnNumber++;
    const turnNum = _currentTurnNumber;
    const isEvent = segment.segment_type === 'event' || !!segment.event_id;
    const isDialogue = segment.segment_type === 'dialogue' && segment.dialogue && segment.dialogue.length > 0;
    const isEnd = segment.content && segment.content.includes('[End of simulation]');

    const segmentDiv = document.createElement('div');
    segmentDiv.className = `story-segment segment-${segment.segment_type}`;
    if (isEvent) segmentDiv.classList.add('segment-event');
    if (isEnd) segmentDiv.classList.add('segment-ending');
    if (segment.action_label) segmentDiv.classList.add(`action-${segment.action_label}`);

    // Alternate even/odd for subtle background differentiation
    segmentDiv.classList.add(turnNum % 2 === 0 ? 'turn-even' : 'turn-odd');

    // Build label with action and focal character info
    const actionKey = segment.action_label || (isEvent ? 'event' : null);
    const actionInfo = actionKey ? ACTION_DISPLAY[actionKey] : null;
    const focalName = segment.focal_character || '';

    let label;
    if (isEnd) {
        label = 'Conclusion';
    } else if (actionInfo && focalName) {
        label = `${actionInfo.icon} ${focalName} — ${actionInfo.name} — Turn ${turnNum}`;
    } else if (actionInfo) {
        label = `${actionInfo.icon} ${actionInfo.name} — Turn ${turnNum}`;
    } else if (isDialogue) {
        label = `💬 Dialogue — Turn ${turnNum}`;
    } else {
        label = `Turn ${turnNum}`;
    };

    // Build the body content: dialogue turns or narrative text
    let bodyHtml;
    if (isDialogue) {
        let locationBanner = '';
        if (segment.location || (segment.colocated_characters && segment.colocated_characters.length > 0)) {
            const locParts = [];
            if (segment.location) locParts.push(`<span class="dialogue-location-place">${escapeHtml(segment.location)}</span>`);
            if (segment.colocated_characters && segment.colocated_characters.length > 0) locParts.push(`<span class="dialogue-location-chars">${segment.colocated_characters.map(escapeHtml).join(', ')}</span>`);
            locationBanner = `<div class="dialogue-location-banner">${locParts.join(' — ')}</div>`;
        }
        bodyHtml = locationBanner + '<div class="dialogue-content">' +
            segment.dialogue.map(turn =>
                `<div class="dialogue-turn">` +
                    `<span class="speaker-name">${escapeHtml(turn.speaker_name)}</span>` +
                    `<span class="speaker-message">\u201c${escapeHtml(turn.message)}\u201d</span>` +
                `</div>`
            ).join('') +
            '</div>';
    } else {
        bodyHtml = `<div class="narrative-text">${formatNarrative(segment.content)}</div>`;
    }

    segmentDiv.innerHTML = `
        <div class="turn-header">
            <span class="turn-badge${isEvent ? ' turn-badge-event' : isEnd ? ' turn-badge-end' : isDialogue ? ' turn-badge-dialogue' : ''}${actionKey ? ` turn-badge-${actionKey}` : ''}">${label}</span>
            <span class="turn-divider"></span>
        </div>
        ${bodyHtml}
    `;

    elements.storyOutput.appendChild(segmentDiv);

    // Scroll to bottom
    elements.storyOutputContainer.scrollTop = elements.storyOutputContainer.scrollHeight;
}

// ===== Story Tree Functions =====
async function generateStoryTree() {
    const apiKey = getApiKey();
    const settings = getSettings();
    
    if (!state.storyName) {
        showToast('Please load a story first', 'error');
        return;
    }
    
    if (!apiKey && !hasApiKeyForCurrentModel()) {
        const provider = detectProvider(elements.modelInput.value);
        showToast(`Please enter your ${provider === 'anthropic' ? 'Anthropic' : provider === 'google' ? 'Google' : 'OpenAI'} API key`, 'error');
        return;
    }
    
    const numSimulations = parseInt(elements.numSimulationsInput.value);
    const maxTurns = parseInt(elements.treeMaxTurnsInput.value);
    
    state.treeGenerating = true;
    state.treeComplete = false;
    state.treeAnalysis = null;
    state.treeSimulationResults = [];
    
    // Update UI
    elements.generateTreeBtn.style.display = 'none';
    elements.resetTreeBtn.style.display = 'block';
    elements.treeStatusValue.textContent = 'Initializing...';
    elements.treeProgressPanel.style.display = 'block';
    elements.treeVisualization.innerHTML = '';
    
    try {
        // Step 1: Start parallel simulations
        const startResponse = await fetch('/api/simulation/parallel/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                story_name: state.storyName,
                checkpoint_index: state.selectedCheckpoint,
                api_key: apiKey,
                max_turns: maxTurns,
                num_simulations: numSimulations,
                model: settings.model,
                temperature: 0.8  // Higher temperature for variety
            })
        });
        
        const startData = await startResponse.json();
        
        if (!startResponse.ok) {
            throw new Error(startData.error || 'Failed to start simulations');
        }
        
        state.treeBatchId = startData.batch_id;
        state.treeSimulations = startData.simulations;
        
        // Show progress grid
        initializeProgressGrid(startData.simulations);
        elements.progressSummary.textContent = `Running ${numSimulations} simulations...`;
        elements.treeStatusValue.textContent = 'Running simulations...';

        // Step 2: Run all simulations to completion
        const runResponse = await fetch('/api/simulation/parallel/run-all', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                batch_id: startData.batch_id
            })
        });
        
        const runData = await runResponse.json();
        
        if (!runResponse.ok) {
            throw new Error(runData.error || 'Failed to run simulations');
        }

        // Mark all branches as complete
        startData.simulations.forEach((_, index) => {
            markBranchComplete(index);
        });
        elements.progressSummary.textContent = `${numSimulations} simulations complete`;
        elements.treeStatusValue.textContent = 'Analyzing stories...';
        
        // Step 3: Analyze the completed simulations
        await analyzeAndVisualizeTree();
        
    } catch (error) {
        showToast(error.message, 'error');
        state.treeGenerating = false;
        elements.treeStatusValue.textContent = 'Error';
    }
}

function initializeProgressGrid(simulations) {
    elements.branchProgressGrid.innerHTML = '';
    
    simulations.forEach((sim, index) => {
        const card = document.createElement('div');
        card.className = 'branch-progress-card';
        card.id = `branch-card-${index}`;
        card.innerHTML = `
            <div class="branch-card-header">
                <span class="branch-icon">&mdash;</span>
                <span class="branch-label">Branch ${index + 1}</span>
            </div>
        `;
        elements.branchProgressGrid.appendChild(card);
    });
}

function markBranchComplete(index) {
    const card = document.getElementById(`branch-card-${index}`);
    if (card) {
        card.classList.add('complete');
        const icon = card.querySelector('.branch-icon');
        if (icon) icon.textContent = '✅';
    }
}

async function analyzeAndVisualizeTree() {
    try {
        const response = await fetch('/api/simulation/parallel/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                batch_id: state.treeBatchId
            })
        });
        
        let data;
        try {
            data = await response.json();
        } catch (parseErr) {
            const text = await response.text().catch(() => '');
            console.error('Analysis response was not JSON:', text.slice(0, 500));
            throw new Error('Server returned an invalid response. Check the terminal for details.');
        }
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to analyze simulations');
        }
        
        state.treeAnalysis = data.analysis;
        state.treeSimulationResults = data.simulations;
        state.treeComplete = true;
        state.treeGenerating = false;
        
        // Render the tree
        renderStoryTree(data.analysis, data.simulations);
        
        elements.treeStatusValue.textContent = 'Complete';
        elements.treeProgressPanel.style.display = 'none';
        elements.branchCounter.textContent = `${data.simulations.length} branches`;
        
        showToast('Story tree generated!', 'success');
        
    } catch (error) {
        showToast(error.message, 'error');
        elements.treeStatusValue.textContent = 'Analysis failed';
        state.treeGenerating = false;
    }
}

function renderStoryTree(analysis, simulations) {
    if (!analysis || !analysis.tree) {
        elements.treeVisualization.innerHTML = `
            <div class="tree-error">
                <p>Could not generate tree visualization. Please try again.</p>
            </div>
        `;
        return;
    }

    const tree = analysis.tree;

    // Build the tree HTML — bottom-up organic tree
    const treeHtml = `
        <div class="story-tree">
            <div class="tree-summary">
                <h3>Story Possibilities</h3>
                <p>${escapeHtml(analysis.summary || '')}</p>
                ${analysis.key_decision_points ? `
                    <div class="decision-points">
                        <strong>Key Decision Points:</strong>
                        <ul>
                            ${analysis.key_decision_points.map(dp => `<li>${escapeHtml(dp)}</li>`).join('')}
                        </ul>
                    </div>
                ` : ''}
            </div>
            <div class="tree-graph" id="tree-graph-inner">
                <div class="tree-canopy-glow"></div>
                ${renderTreeNode(tree, simulations, 0)}
                <div class="tree-trunk-line"></div>
                <div class="tree-ground"></div>
            </div>
        </div>
    `;

    elements.treeVisualization.innerHTML = treeHtml;

    // Add click handlers for leaf branch nodes
    document.querySelectorAll('.tree-node[data-simulations]').forEach(node => {
        node.addEventListener('click', () => {
            const simIndices = JSON.parse(node.dataset.simulations);
            showBranchDetail(node.dataset.label, node.dataset.description, simIndices, simulations);
        });
    });

    // Draw SVG connectors after layout
    requestAnimationFrame(() => drawTreeConnectors());
}

function renderTreeNode(node, simulations, depth) {
    if (!node) return '';

    const hasChildren = node.children && node.children.length > 0;
    const isLeaf = !hasChildren;
    const isRoot = depth === 0;
    const simIndices = node.simulations || [];

    // Leaf palette — several shades of forest green
    const leafBorders = ['#52b788', '#40916c', '#74c69d', '#4a9e70', '#3d8a5f', '#5aae80'];
    const leafBgs     = ['#1a3d2a', '#152e1f', '#1e4530', '#1b3524', '#1f3d28', '#162819'];
    // Branch (internal) palette — warm woods
    const branchBorders = ['#9a7040', '#8B6035', '#a07848', '#7a5230'];
    const branchBgs     = ['#2c1a08', '#3a2210', '#281508', '#201406'];

    let borderColor, nodeBg, nodeClass;
    if (isRoot) {
        borderColor = '#a07a45';
        nodeBg      = '#2a1503';
        nodeClass   = 'trunk';
    } else if (isLeaf) {
        const idx = simIndices.length > 0 ? simIndices[0] : depth;
        borderColor = leafBorders[idx % leafBorders.length];
        nodeBg      = leafBgs[idx % leafBgs.length];
        nodeClass   = 'leaf';
    } else {
        borderColor = branchBorders[depth % branchBorders.length];
        nodeBg      = branchBgs[depth % branchBgs.length];
        nodeClass   = 'branch';
    }

    // Randomize leaf sway delay so they don't all sway in sync
    const swayDelay = isLeaf ? `--sway-delay: ${(Math.random() * 3).toFixed(1)}s;` : '';

    let html = `
        <div class="tree-branch depth-${depth}"
             style="--branch-color: ${borderColor}; --node-bg: ${nodeBg}; ${swayDelay}"
             data-depth="${depth}"
             data-is-leaf="${isLeaf ? '1' : '0'}">
            <div class="tree-node ${nodeClass}"
                 data-label="${escapeHtml(node.label || '')}"
                 data-description="${escapeHtml(node.description || '')}"
                 ${isLeaf ? `data-simulations='${JSON.stringify(simIndices)}'` : ''}>
                <div class="node-content">
                    <div class="node-label">${escapeHtml(node.label || 'Branch')}</div>
                    ${!isLeaf ? `<div class="node-description">${escapeHtml(node.description || '')}</div>` : ''}
                    ${isLeaf && simIndices.length > 0 ? `
                        <div class="node-simulations">
                            ${simIndices.map(i => `<span class="sim-badge">Branch ${i + 1}</span>`).join('')}
                        </div>
                    ` : ''}
                </div>
            </div>
    `;

    if (hasChildren) {
        html += `<div class="tree-children">`;
        node.children.forEach(child => {
            html += renderTreeNode(child, simulations, depth + 1);
        });
        html += `</div>`;
    }

    html += `</div>`;
    return html;
}

function drawTreeConnectors() {
    const graph = document.getElementById('tree-graph-inner');
    if (!graph) return;

    const existing = graph.querySelector('.tree-svg-connectors');
    if (existing) existing.remove();

    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.classList.add('tree-svg-connectors');
    const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
    svg.appendChild(defs);

    const graphRect = graph.getBoundingClientRect();
    let gradIdx = 0;

    graph.querySelectorAll('.tree-branch').forEach(branch => {
        const childrenContainer = branch.querySelector(':scope > .tree-children');
        if (!childrenContainer) return;

        const parentNode = branch.querySelector(':scope > .tree-node');
        if (!parentNode) return;

        const depth = parseInt(branch.dataset.depth || '0');
        const parentRect = parentNode.getBoundingClientRect();
        // Top-down: connect from parent BOTTOM downward to child TOP
        const px = parentRect.left + parentRect.width / 2 - graphRect.left;
        const py = parentRect.bottom - graphRect.top;
        const parentColor = getComputedStyle(branch).getPropertyValue('--branch-color').trim() || '#8B6035';

        childrenContainer.querySelectorAll(':scope > .tree-branch > .tree-node').forEach(childNode => {
            const childBranch = childNode.parentElement;
            const isChildLeaf = childBranch.dataset.isLeaf === '1';
            const childColor = getComputedStyle(childBranch).getPropertyValue('--branch-color').trim() || parentColor;

            const childRect = childNode.getBoundingClientRect();
            const cx = childRect.left + childRect.width / 2 - graphRect.left;
            const cy = childRect.top - graphRect.top;

            // Stroke tapers: thick near trunk, thin at leaf tips
            const strokeWidth = isChildLeaf ? 2 : Math.max(2, 7 - depth * 1.5);

            // Gradient from parent (trunk) colour to child colour
            const gradId = `tg${gradIdx++}`;
            const grad = document.createElementNS('http://www.w3.org/2000/svg', 'linearGradient');
            grad.setAttribute('id', gradId);
            grad.setAttribute('gradientUnits', 'userSpaceOnUse');
            grad.setAttribute('x1', px); grad.setAttribute('y1', py);
            grad.setAttribute('x2', cx); grad.setAttribute('y2', cy);
            const s1 = document.createElementNS('http://www.w3.org/2000/svg', 'stop');
            s1.setAttribute('offset', '0%');   s1.setAttribute('stop-color', parentColor);
            const s2 = document.createElementNS('http://www.w3.org/2000/svg', 'stop');
            s2.setAttribute('offset', '100%'); s2.setAttribute('stop-color', childColor);
            grad.appendChild(s1); grad.appendChild(s2);
            defs.appendChild(grad);

            // Organic S-curve: parent bottom → child top (upward)
            const midY = py + (cy - py) * 0.45;
            // Add slight horizontal wobble for organic feel
            const wobble = (Math.random() - 0.5) * 6;
            const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
            path.setAttribute('d', `M ${px} ${py} C ${px + wobble} ${midY}, ${cx - wobble} ${midY}, ${cx} ${cy}`);
            path.setAttribute('stroke', `url(#${gradId})`);
            path.setAttribute('stroke-width', strokeWidth);
            path.setAttribute('fill', 'none');
            path.setAttribute('stroke-opacity', '0.9');
            path.setAttribute('stroke-linecap', 'round');
            svg.appendChild(path);
        });
    });

    graph.style.position = 'relative';
    graph.appendChild(svg);

}

function showBranchDetail(label, description, simIndices, simulations) {
    elements.detailBranchTitle.textContent = label || 'Branch Details';
    
    let contentHtml = `<p class="detail-description">${escapeHtml(description || '')}</p>`;
    
    simIndices.forEach(index => {
        const sim = simulations[index];
        if (!sim) return;
        
        contentHtml += `
            <div class="simulation-detail">
                <h4>Branch ${index + 1}</h4>
                <div class="simulation-meta">
                    <span>Turns: ${sim.turn_count || 0}</span>
                </div>
        `;

        // Show full story text
        if (sim.segments && sim.segments.length > 0) {
            contentHtml += `<div class="simulation-segments">`;
            let turnNum = 0;
            sim.segments.forEach(seg => {
                turnNum++;
                const isEvent = seg.segment_type === 'event' || !!seg.event_id;
                const isDialogue = seg.segment_type === 'dialogue' && seg.dialogue && seg.dialogue.length > 0;
                const isEnd = seg.content && seg.content.includes('[End of simulation]');
                const actionKey = seg.action_label || (isEvent ? 'event' : null);
                const actionInfo = actionKey ? ACTION_DISPLAY[actionKey] : null;
                const focalName = seg.focal_character || '';

                let turnLabel;
                if (isEnd) {
                    turnLabel = 'Conclusion';
                } else if (actionInfo && focalName) {
                    turnLabel = `${actionInfo.icon} ${focalName} — ${actionInfo.name}`;
                } else if (actionInfo) {
                    turnLabel = `${actionInfo.icon} ${actionInfo.name} — Turn ${turnNum}`;
                } else if (isDialogue) {
                    turnLabel = `💬 Dialogue — Turn ${turnNum}`;
                } else {
                    turnLabel = `Turn ${turnNum}`;
                }

                const badgeClass = isEvent ? ' turn-badge-event' : isEnd ? ' turn-badge-end' : isDialogue ? ' turn-badge-dialogue' : '';
                const actionClass = actionKey ? ` turn-badge-${actionKey}` : '';

                contentHtml += `<div class="story-segment segment-${seg.segment_type}${isEvent ? ' segment-event' : ''}${isEnd ? ' segment-ending' : ''}${seg.action_label ? ` action-${seg.action_label}` : ''} ${turnNum % 2 === 0 ? 'turn-even' : 'turn-odd'}">`;
                contentHtml += `<div class="turn-header"><span class="turn-badge${badgeClass}${actionClass}">${turnLabel}</span><span class="turn-divider"></span></div>`;

                if (isDialogue) {
                    if (seg.location || (seg.colocated_characters && seg.colocated_characters.length > 0)) {
                        const locParts = [];
                        if (seg.location) locParts.push(`<span class="dialogue-location-place">${escapeHtml(seg.location)}</span>`);
                        if (seg.colocated_characters && seg.colocated_characters.length > 0) locParts.push(`<span class="dialogue-location-chars">${seg.colocated_characters.map(escapeHtml).join(', ')}</span>`);
                        contentHtml += `<div class="dialogue-location-banner">${locParts.join(' \u2014 ')}</div>`;
                    }
                    contentHtml += `<div class="dialogue-content">`;
                    seg.dialogue.forEach(turn => {
                        contentHtml += `<div class="dialogue-turn"><span class="speaker-name">${escapeHtml(turn.speaker_name)}</span><span class="speaker-message">${escapeHtml(turn.message)}</span></div>`;
                    });
                    contentHtml += `</div>`;
                } else if (seg.content) {
                    contentHtml += `<div class="narrative-text">${formatNarrative(seg.content)}</div>`;
                }

                contentHtml += `</div>`;
            });
            contentHtml += `</div>`;
        } else {
            contentHtml += `<p><em>No story content generated for this branch.</em></p>`;
        }
        
        contentHtml += `</div>`;
    });
    
    elements.detailContent.innerHTML = contentHtml;
    elements.branchDetailPanel.style.display = 'flex';
}

function closeBranchDetail() {
    elements.branchDetailPanel.style.display = 'none';
}

async function resetStoryTree() {
    state.treeGenerating = false;
    
    if (state.treeBatchId) {
        try {
            await fetch('/api/simulation/parallel/reset', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    batch_id: state.treeBatchId
                })
            });
        } catch (e) {
            // Ignore reset errors
        }
    }
    
    state.treeBatchId = null;
    state.treeSimulations = [];
    state.treeComplete = false;
    state.treeAnalysis = null;
    state.treeSimulationResults = [];
    
    // Reset UI
    elements.treeVisualization.innerHTML = `
        <div class="tree-placeholder">
            <h3>Story Tree Explorer</h3>
            <p>Generate parallel story branches to see how the narrative could unfold in different directions. The AI will analyze common themes and create an organic visualization of story possibilities.</p>
        </div>
    `;
    
    elements.treeProgressPanel.style.display = 'none';
    elements.branchProgressGrid.innerHTML = '';
    elements.treeStatusValue.textContent = 'Ready';
    elements.branchCounter.textContent = '';
    elements.branchDetailPanel.style.display = 'none';
    
    elements.generateTreeBtn.style.display = 'block';
    elements.resetTreeBtn.style.display = 'none';
    
    showToast('Story tree reset', 'info');
}

// ===== UI Update Functions =====
function updateCharacterSelect() {
    elements.characterSelect.innerHTML = '';
    
    state.characters.forEach(char => {
        const option = document.createElement('option');
        option.value = char.id;
        option.textContent = char.name;
        elements.characterSelect.appendChild(option);
    });
}

function updateCheckpointSlider() {
    const maxCheckpoint = state.checkpoints.length - 1;
    elements.checkpointSlider.max = maxCheckpoint;
    elements.checkpointSlider.value = 0;
    elements.checkpointValue.textContent = '0';
}

function showChatInterface() {
    elements.welcomeState.style.display = 'none';
    elements.tabBar.style.display = 'flex';
    elements.storyControls.style.display = 'block';
    
    // Default to chat tab
    switchTab('chat');
    
    elements.chatInput.disabled = false;
    elements.sendBtn.disabled = false;
}

function renderMessages(history) {
    elements.messages.innerHTML = '';
    
    history.forEach(msg => {
        addMessage(msg.inner_voice, 'inner-voice', null, false);
        addMessage(msg.response, 'character', msg.character_name, false);
    });
    
    scrollToBottom();
}

function addMessage(text, type, characterName = null, scroll = true) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message message-${type}`;
    
    const label = type === 'inner-voice' ? 'User' : characterName || 'Character';
    
    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="message-label">${label}</div>
            <div class="message-text">${escapeHtml(text)}</div>
        </div>
    `;
    
    elements.messages.appendChild(messageDiv);
    
    if (scroll) {
        scrollToBottom();
    }
}

function scrollToBottom() {
    elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Redraw tree connectors on resize (debounced)
let _resizeTimer;
window.addEventListener('resize', () => {
    clearTimeout(_resizeTimer);
    _resizeTimer = setTimeout(() => drawTreeConnectors(), 150);
});

// ===== Event Listeners =====
function initEventListeners() {
    // Story selection
    elements.storySelect.addEventListener('change', () => {
        const hasSelection = elements.storySelect.value !== '';
        elements.loadStoryBtn.disabled = !hasSelection;
        elements.reparseBtn.disabled = !hasSelection;
    });
    
    // Load story buttons
    elements.loadStoryBtn.addEventListener('click', () => loadStory(false));
    elements.reparseBtn.addEventListener('click', () => loadStory(true));
    
    // Temperature slider
    elements.temperatureSlider.addEventListener('input', (e) => {
        elements.tempValue.textContent = e.target.value;
    });
    
    // Character select
    elements.characterSelect.addEventListener('change', async (e) => {
        state.selectedCharacter = e.target.value;
        await loadCheckpointInfo();
    });
    
    // Checkpoint slider
    elements.checkpointSlider.addEventListener('input', (e) => {
        elements.checkpointValue.textContent = e.target.value;
    });
    
    elements.checkpointSlider.addEventListener('change', async (e) => {
        state.selectedCheckpoint = parseInt(e.target.value);
        elements.simCheckpoint.textContent = state.selectedCheckpoint;
        elements.treeCheckpoint.textContent = state.selectedCheckpoint;
        await loadCheckpointInfo();
        
        // Reset simulation if checkpoint changes
        if (state.simulationKey) {
            await resetSimulation();
        }
        
        // Reset tree if checkpoint changes
        if (state.treeBatchId) {
            await resetStoryTree();
        }
    });
    
    // Clear history
    elements.clearHistoryBtn.addEventListener('click', clearHistory);
    
    // Chat input
    elements.chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    
    elements.sendBtn.addEventListener('click', sendMessage);
    
    // Tab switching
    elements.tabBtns.forEach(btn => {
        btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });
    
    // Simulation controls
    elements.startSimulationBtn.addEventListener('click', startSimulation);
    elements.stopSimulationBtn.addEventListener('click', toggleSimulation);
    elements.resetSimulationBtn.addEventListener('click', resetSimulation);
    
    // Tree controls
    elements.generateTreeBtn.addEventListener('click', generateStoryTree);
    elements.resetTreeBtn.addEventListener('click', resetStoryTree);
    elements.closeDetailBtn.addEventListener('click', closeBranchDetail);
}

// ===== Initialize ===== 
document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
});
