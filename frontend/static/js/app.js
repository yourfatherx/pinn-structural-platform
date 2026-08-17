// PINN Structural Analysis Platform - Frontend JavaScript

let currentSolverId = null;

// Problem templates
const problemTemplates = {
    cantilever: {
        description: 'Fixed-free beam with end load',
        geometry: {
            length: 10.0,
            height: 1.0
        },
        load: -1000.0,
        params: ['length', 'height']
    },
    plate_hole: {
        description: 'Stress concentration around circular hole',
        geometry: {
            width: 4.0,
            height: 4.0,
            hole_radius: 0.5
        },
        load: 100e6,
        params: ['width', 'height', 'hole_radius']
    },
    simply_supported: {
        description: 'Beam supported at both ends',
        geometry: {
            length: 8.0,
            height: 0.5
        },
        load: -5000.0,
        params: ['length', 'height']
    }
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    updateProblemParams();
});

// Update problem parameters based on selection
function updateProblemParams() {
    const problemType = document.getElementById('problemType').value;
    const template = problemTemplates[problemType];

    // Update description
    document.getElementById('problemDescription').textContent = template.description;

    // Update load
    document.getElementById('load').value = template.load;

    // Update geometry parameters
    const geometryDiv = document.getElementById('geometryParams');
    geometryDiv.innerHTML = '';

    template.params.forEach(param => {
        const value = template.geometry[param];
        const label = param.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase());

        const row = document.createElement('div');
        row.className = 'param-row';
        row.innerHTML = `
            <label for="${param}">${label} (m):</label>
            <input type="number" id="${param}" value="${value}" step="0.1" min="0.1">
        `;
        geometryDiv.appendChild(row);
    });
}

// Show/hide tabs
function showTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-pane').forEach(pane => {
        pane.classList.remove('active');
    });
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });

    // Show selected tab
    document.getElementById(`${tabName}Tab`).classList.add('active');
    event.target.classList.add('active');
}

// Show status message
function showStatus(message, type = 'info') {
    const statusDiv = document.getElementById('status');
    statusDiv.textContent = message;
    statusDiv.className = `status ${type}`;
}

// Solve problem
async function solveProblem() {
    const solveBtn = document.getElementById('solveBtn');
    solveBtn.disabled = true;
    solveBtn.innerHTML = '<span class="spinner"></span> Solving...';

    showStatus('Setting up problem and training PINN...', 'loading');

    try {
        // Gather parameters
        const problemType = document.getElementById('problemType').value;
        const material = document.getElementById('material').value;
        const load = parseFloat(document.getElementById('load').value);
        const epochs = parseInt(document.getElementById('epochs').value);
        const nInterior = parseInt(document.getElementById('nInterior').value);
        const nBoundary = parseInt(document.getElementById('nBoundary').value);

        // Get geometry parameters
        const template = problemTemplates[problemType];
        const geometry = {};
        template.params.forEach(param => {
            geometry[param] = parseFloat(document.getElementById(param).value);
        });

        // Call API
        const response = await axios.post('/api/solve', {
            problem_type: problemType,
            material: material,
            geometry: geometry,
            load: load,
            training: {
                epochs: epochs,
                n_interior: nInterior,
                n_boundary: nBoundary
            }
        });

        if (response.data.success) {
            currentSolverId = response.data.solver_id;

            showStatus(`✓ Training complete! Final loss: ${response.data.history.loss.slice(-1)[0].toExponential(2)}`, 'success');

            // Plot training history
            plotTrainingHistory(response.data.history);

            // Show training info
            const infoDiv = document.getElementById('trainingInfo');
            infoDiv.innerHTML = `
                <div class="metric">
                    <span class="metric-label">Device:</span>
                    <span class="metric-value">${response.data.device.toUpperCase()}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Epochs:</span>
                    <span class="metric-value">${response.data.epochs}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Final Loss:</span>
                    <span class="metric-value">${response.data.history.loss.slice(-1)[0].toExponential(3)}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">PDE Loss:</span>
                    <span class="metric-value">${response.data.history.loss_pde.slice(-1)[0].toExponential(3)}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">BC Loss:</span>
                    <span class="metric-value">${response.data.history.loss_bc.slice(-1)[0].toExponential(3)}</span>
                </div>
            `;

            // Enable visualization tabs
            document.querySelectorAll('.viz-controls button').forEach(btn => {
                btn.disabled = false;
            });
        }

    } catch (error) {
        console.error('Error:', error);
        showStatus(`✗ Error: ${error.response?.data?.error || error.message}`, 'error');
    } finally {
        solveBtn.disabled = false;
        solveBtn.innerHTML = '🚀 Solve Problem';
    }
}

// Plot training history
function plotTrainingHistory(history) {
    const epochs = Array.from({length: history.loss.length}, (_, i) => i);

    const trace1 = {
        x: epochs,
        y: history.loss,
        name: 'Total Loss',
        type: 'scatter',
        line: {color: '#2563eb', width: 2}
    };

    const trace2 = {
        x: epochs,
        y: history.loss_pde,
        name: 'PDE Loss',
        type: 'scatter',
        line: {color: '#10b981', width: 2}
    };

    const trace3 = {
        x: epochs,
        y: history.loss_bc,
        name: 'BC Loss',
        type: 'scatter',
        line: {color: '#f59e0b', width: 2}
    };

    const layout = {
        title: 'Training Loss History',
        xaxis: {title: 'Epoch'},
        yaxis: {title: 'Loss', type: 'log'},
        showlegend: true,
        legend: {x: 0.7, y: 1},
        margin: {t: 50, b: 50, l: 60, r: 30},
        plot_bgcolor: '#f8fafc',
        paper_bgcolor: '#ffffff'
    };

    Plotly.newPlot('trainingPlot', [trace1, trace2, trace3], layout, {responsive: true});
}

// Visualize results
async function visualize(plotType) {
    if (!currentSolverId) {
        showStatus('Please solve a problem first', 'warning');
        return;
    }

    const vizDiv = plotType.startsWith('stress_') ?
        document.getElementById('stressViz') :
        document.getElementById('displacementViz');

    vizDiv.innerHTML = '<div style="text-align: center; padding: 50px;">Generating visualization...</div>';

    try {
        const response = await axios.get(`/api/visualize/${currentSolverId}/${plotType}`);

        if (response.data.image) {
            vizDiv.innerHTML = `<img src="data:image/png;base64,${response.data.image}" alt="${response.data.title}">`;
        }

    } catch (error) {
        console.error('Error:', error);
        vizDiv.innerHTML = `<div style="color: #ef4444; padding: 20px;">Error: ${error.response?.data?.error || error.message}</div>`;
    }
}

// Probe point
async function probePoint() {
    if (!currentSolverId) {
        showStatus('Please solve a problem first', 'warning');
        return;
    }

    const x = parseFloat(document.getElementById('probeX').value);
    const y = parseFloat(document.getElementById('probeY').value);

    try {
        const response = await axios.post(`/api/probe/${currentSolverId}`, {x, y});

        const result = response.data;
        const resultsDiv = document.getElementById('probeResults');

        resultsDiv.innerHTML = `
            <h4 style="margin-bottom: 15px; color: #2563eb;">Point (${x.toFixed(2)}, ${y.toFixed(2)})</h4>

            <h5 style="margin-top: 15px; margin-bottom: 10px;">Displacement</h5>
            <div class="metric">
                <span class="metric-label">u_x:</span>
                <span class="metric-value">${result.displacement.x.toExponential(3)} m</span>
            </div>
            <div class="metric">
                <span class="metric-label">u_y:</span>
                <span class="metric-value">${result.displacement.y.toExponential(3)} m</span>
            </div>
            <div class="metric">
                <span class="metric-label">Magnitude:</span>
                <span class="metric-value">${result.displacement.magnitude.toExponential(3)} m</span>
            </div>

            <h5 style="margin-top: 15px; margin-bottom: 10px;">Stress</h5>
            <div class="metric">
                <span class="metric-label">σ_xx:</span>
                <span class="metric-value">${(result.stress.xx / 1e6).toFixed(2)} MPa</span>
            </div>
            <div class="metric">
                <span class="metric-label">σ_yy:</span>
                <span class="metric-value">${(result.stress.yy / 1e6).toFixed(2)} MPa</span>
            </div>
            <div class="metric">
                <span class="metric-label">σ_xy:</span>
                <span class="metric-value">${(result.stress.xy / 1e6).toFixed(2)} MPa</span>
            </div>
            <div class="metric">
                <span class="metric-label">Von Mises:</span>
                <span class="metric-value">${(result.stress.von_mises / 1e6).toFixed(2)} MPa</span>
            </div>
        `;

    } catch (error) {
        console.error('Error:', error);
        showStatus(`Error probing point: ${error.response?.data?.error || error.message}`, 'error');
    }
}
