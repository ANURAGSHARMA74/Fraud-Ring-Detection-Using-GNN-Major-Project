document.addEventListener('DOMContentLoaded', () => {
    initThemeToggle();
    initMobileMenu();

    // Route based initialization
    const path = window.location.pathname;
    
    if (path.includes('detect.html') || path === '/' && !document.getElementById('detectForm')) {
        // Just in case we are on detect page
        const detectForm = document.getElementById('detectForm');
        if (detectForm) {
            initDetectionSim();
        }
        
        const downloadPdfBtn = document.getElementById('downloadPdfBtn');
        if (downloadPdfBtn) {
            downloadPdfBtn.addEventListener('click', generatePDFReport);
        }
    }
    if (path.includes('dashboard.html')) {
        initDashboardCharts();
        animateCounters();
    }
    if (path.includes('network.html')) {
        initNetworkVisualization();
    }
});

function initThemeToggle() {
    const toggleBtn = document.getElementById('themeToggle');
    if (!toggleBtn) return;
    
    const icon = toggleBtn.querySelector('i');
    
    // Check local storage preference
    if (localStorage.getItem('theme') === 'dark') {
        document.body.classList.add('dark-mode');
        icon.classList.remove('fa-moon');
        icon.classList.add('fa-sun'); // Show sun when in dark mode to suggest returning to light mode
    }

    toggleBtn.addEventListener('click', () => {
        document.body.classList.toggle('dark-mode');
        
        if (document.body.classList.contains('dark-mode')) {
            localStorage.setItem('theme', 'dark');
            icon.classList.remove('fa-moon');
            icon.classList.add('fa-sun');
        } else {
            localStorage.setItem('theme', 'light');
            icon.classList.remove('fa-sun');
            icon.classList.add('fa-moon');
        }
    });
}

function initMobileMenu() {
    const mobileBtn = document.getElementById('mobileMenuBtn');
    const navLinks = document.getElementById('navLinks');
    
    if (!mobileBtn || !navLinks) return;
    
    mobileBtn.addEventListener('click', () => {
        navLinks.classList.toggle('active');
    });
}

/* 
 * Detection Simulation Logic 
 */
function initDetectionSim() {
    const form = document.getElementById('detectForm');
    const detectBtn = document.getElementById('detectBtn');
    const loadingSection = document.getElementById('loadingSection');
    const resultSection = document.getElementById('resultSection');

    // UI Elements to update
    const uiProbValue = document.getElementById('probValue');
    const uiProbFill = document.getElementById('probFill');
    const uiStatusBadge = document.getElementById('statusBadge');
    
    const uiTotalConns = document.getElementById('statConnections');
    const uiIncoming = document.getElementById('statIncoming');
    const uiOutgoing = document.getElementById('statOutgoing');
    const uiConnectedFraud = document.getElementById('statConnectedFraud');
    
    const uiReasoning = document.getElementById('aiReasoning');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const txId = document.getElementById('txId').value;
        const model = document.getElementById('modelSelect').value;
        
        if (!txId) return alert('Please enter a Transaction ID');

        // Reset UI
        resultSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');
        detectBtn.disabled = true;

        try {
            // Call the real Flask Backend
            const response = await fetch('/api/detect', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ txId: txId, model: model })
            });
            
            const data = await response.json();
            
            if (!data.success) {
                loadingSection.classList.add('hidden');
                detectBtn.disabled = false;
                alert(data.error || 'Prediction failed. The TX ID may not exist in the dataset.');
                return;
            }

            // Populate UI dynamically from backend Model
            const probPercent = (data.prob * 100).toFixed(1);
            const isFraud = data.is_fraud;
            const statusText = isFraud ? 'Fraud Detected' : 'Normal Transaction';
            
            uiProbValue.innerText = `${probPercent}%`;
            uiProbFill.style.width = `${probPercent}%`;
            
            if (isFraud) {
                uiProbValue.className = 'text-danger';
                uiProbFill.style.backgroundColor = 'var(--danger-red)';
                uiStatusBadge.className = 'badge badge-danger';
                uiStatusBadge.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> ${statusText}`;
            } else {
                uiProbValue.className = 'text-success';
                uiProbFill.style.backgroundColor = 'var(--success-green)';
                uiStatusBadge.className = 'badge badge-success';
                uiStatusBadge.innerHTML = `<i class="fa-solid fa-check-circle"></i> ${statusText}`;
            }

            uiTotalConns.innerText = data.total_degree;
            uiIncoming.innerText = data.in_degree;
            uiOutgoing.innerText = data.out_degree;
            uiConnectedFraud.innerText = data.fraud_neighbors;
            
            uiReasoning.innerText = data.reasoning;

            // Show results
            loadingSection.classList.add('hidden');
            resultSection.classList.remove('hidden');
            
        } catch (error) {
            console.error("Backend request failed:", error);
            alert("Error connecting to the ML backend API (Ensure app.py is running).");
            loadingSection.classList.add('hidden');
        } finally {
            detectBtn.disabled = false;
        }
    });
}

function animateCounters() {
    const counters = document.querySelectorAll('.counter');
    const speed = 200; // The lower the slower

    counters.forEach(counter => {
        const updateCount = () => {
            const target = +counter.getAttribute('data-target');
            const count = +counter.innerText.replace(/,/g, '');

            const inc = target / speed;

            if (count < target) {
                counter.innerText = Math.ceil(count + inc).toLocaleString();
                setTimeout(updateCount, 1);
            } else {
                counter.innerText = target.toLocaleString();
            }
        };

        updateCount();
    });
}

function initDashboardCharts() {
    // Requires Chart.js
    if (typeof Chart === 'undefined') return;

    // Set chart defaults for dark mode theme if applicable
    const isDarkMode = document.body.classList.contains('dark-mode');
    const textColor = isDarkMode ? '#94a3b8' : '#475569';
    
    Chart.defaults.color = textColor;
    Chart.defaults.font.family = "'Inter', sans-serif";

    // 1. Pie Chart - Fraud vs Normal
    const ctxPie = document.getElementById('fraudPieChart');
    if (ctxPie) {
        new Chart(ctxPie, {
            type: 'doughnut',
            data: {
                labels: ['Normal (Licit)', 'Fraud (Illicit)', 'Unknown / Unlabeled'],
                datasets: [{
                    data: [42019, 4545, 157205], 
                    backgroundColor: [
                        '#16a34a', // Success Green
                        '#dc2626', // Danger Red
                        '#94a3b8'  // Unlabeled Slate Grey
                    ],
                    borderWidth: 0,
                    hoverOffset: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom' }
                },
                cutout: '70%'
            }
        });
    }

    // 2. Bar Chart - Model Comparison
    const ctxBar = document.getElementById('modelBarChart');
    if (ctxBar) {
        new Chart(ctxBar, {
            type: 'bar',
            data: {
                labels: ['GCN', 'GraphSAGE', 'GAT (Best)'],
                datasets: [{
                    label: 'Model Accuracy (%)',
                    data: [94.4, 96.9, 96.5],
                    backgroundColor: [
                        'rgba(37, 99, 235, 0.4)',
                        'rgba(37, 99, 235, 0.6)',
                        '#2563eb' // Highlight best model
                    ],
                    borderColor: '#2563eb',
                    borderWidth: 1,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { 
                        beginAtZero: false, 
                        min: 80,
                        grid: { color: isDarkMode ? 'rgba(255,255,255,0.05)' : 'rgba(0,0,0,0.1)' } 
                    },
                    x: {
                        grid: { display: false }
                    }
                },
                plugins: {
                    legend: { display: false }
                }
            }
        });
    }
}

function initNetworkVisualization() {
    // Requires Vis.js
    if (typeof vis === 'undefined') return;

    const container = document.getElementById('networkCanvas');
    if (!container) return;

    // Generate mock graph data simulating a Bitcoin transaction subgraph
    const nodes = new vis.DataSet([]);
    const edges = new vis.DataSet([]);

    const numNodes = 60;
    
    // Create random nodes
    for (let i = 1; i <= numNodes; i++) {
        // approx 15% fraud
        const isFraud = Math.random() < 0.15;
        
        let colorObj = {};
        if (isFraud) {
            colorObj = {
                background: '#ef4444', 
                border: '#b91c1c',
                highlight: { background: '#f87171', border: '#991b1b' }
            };
        } else {
            colorObj = {
                background: '#38bdf8', 
                border: '#0369a1',
                highlight: { background: '#7dd3fc', border: '#0284c7' } // Blue nodes
            };
        }

        nodes.add({
            id: i,
            label: isFraud ? 'Fraud' : 'Normal',
            title: `Tx ID: ...${Math.floor(Math.random() * 10000)}<br>Type: ${isFraud ? 'Illicit' : 'Standard'}`,
            color: colorObj,
            size: isFraud ? 25 : 15,
            font: { color: document.body.classList.contains('dark-mode') ? '#f8fafc' : '#0f172a', size: 10 }
        });
    }

    // Create random edges (scale-free-like)
    for (let i = 1; i <= numNodes; i++) {
        // Connect to 1-3 random nodes
        const numConns = Math.floor(Math.random() * 3) + 1;
        for (let j = 0; j < numConns; j++) {
            const target = Math.floor(Math.random() * numNodes) + 1;
            if (target !== i) {
                edges.add({
                    from: i,
                    to: target,
                    arrows: 'to',
                    color: { color: 'rgba(148, 163, 184, 0.4)' },
                    physics: true
                });
            }
        }
    }

    const data = { nodes: nodes, edges: edges };
    const options = {
        nodes: {
            shape: 'dot',
            scaling: { min: 10, max: 30 }
        },
        edges: {
            smooth: { type: 'continuous' }
        },
        physics: {
            barnesHut: {
                gravitationalConstant: -15000,
                centralGravity: 0.5,
                springLength: 80,
                springConstant: 0.05
            },
            stabilization: { iterations: 150 }
        },
        interaction: { hover: true, tooltipDelay: 200 }
    };

    new vis.Network(container, data, options);
}

function generatePDFReport() {
    if (typeof window.jspdf === 'undefined') {
        alert("PDF Library failed to load. Please check your internet connection.");
        return;
    }
    
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();
    
    // Scrape data from DOM
    const txId = document.getElementById('txId').value;
    const modelSelect = document.getElementById('modelSelect');
    const model = modelSelect ? modelSelect.options[modelSelect.selectedIndex].text : "Unknown Model";
    const prob = document.getElementById('probValue').innerText;
    const status = document.getElementById('statusBadge').innerText;
    
    const totalConn = document.getElementById('statConnections').innerText;
    const inConn = document.getElementById('statIncoming').innerText;
    const outConn = document.getElementById('statOutgoing').innerText;
    const fraudConn = document.getElementById('statConnectedFraud').innerText;
    const reasoning = document.getElementById('aiReasoning').innerText;
    
    if (!txId || prob === '0%' || reasoning.includes('Waiting for analysis')) {
        alert("Please run a detection first before generating a report.");
        return;
    }

    // Formatting
    doc.setFont("helvetica", "bold");
    doc.setFontSize(22);
    doc.text("CryptoShield - Detection Report", 20, 20);
    
    doc.setFontSize(12);
    doc.setFont("helvetica", "normal");
    const date = new Date().toLocaleString();
    doc.text(`Generated on: ${date}`, 20, 30);
    
    doc.line(20, 35, 190, 35);
    
    doc.setFontSize(16);
    doc.setFont("helvetica", "bold");
    doc.text("Transaction Details", 20, 45);
    
    doc.setFontSize(12);
    doc.setFont("helvetica", "normal");
    doc.text(`Transaction ID: ${txId}`, 20, 55);
    doc.text(`Model Evaluated: ${model}`, 20, 65);
    
    doc.setFont("helvetica", "bold");
    doc.text(`Status: ${status}`, 20, 80);
    doc.text(`Fraud Probability: ${prob}`, 20, 90);
    
    doc.line(20, 95, 190, 95);
    
    doc.setFontSize(16);
    doc.text("Network Topography", 20, 105);
    
    doc.setFontSize(12);
    doc.setFont("helvetica", "normal");
    doc.text(`Total Degree Connected: ${totalConn}`, 20, 115);
    doc.text(`Incoming Edges: ${inConn}`, 20, 125);
    doc.text(`Outgoing Edges: ${outConn}`, 20, 135);
    doc.text(`2-Hop Known Illicit Entities: ${fraudConn}`, 20, 145);
    
    doc.line(20, 150, 190, 150);
    
    doc.setFontSize(16);
    doc.setFont("helvetica", "bold");
    doc.text("Explainable AI Reasoning", 20, 160);
    
    doc.setFontSize(12);
    doc.setFont("helvetica", "normal");
    
    // Reasoning might be long, so split text
    const splitReasoning = doc.splitTextToSize(reasoning, 170);
    doc.text(splitReasoning, 20, 170);
    
    doc.save(`CryptoShield_Report_${txId}.pdf`);
}
