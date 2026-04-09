<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CryptoShield | Detect Fraud</title>
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <!-- FontAwesome for Icons -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <!-- jsPDF for Reports -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
    <!-- Custom CSS -->
    <link rel="stylesheet" href="css/styles.css">
</head>
<body>

    <!-- Navigation -->
    <nav class="navbar">
        <div class="container nav-container">
            <div class="logo">
                <i class="fa-solid fa-shield-halved"></i>
                <span>CryptoShield</span>
            </div>
            <ul class="nav-links" id="navLinks">
                <li><a href="index.html">Home</a></li>
                <li><a href="detect.html" class="active">Detect</a></li>
                <li><a href="dashboard.html">Dashboard</a></li>
                <li><a href="models.html">Models</a></li>
                <li><a href="network.html">Network</a></li>
                <li><a href="about.html">About</a></li>
                <li><a href="contact.html">Contact</a></li>
            </ul>
            <div style="display: flex; gap: 1rem; align-items: center;">
                <button id="themeToggle" class="btn btn-secondary" style="border: none; font-size: 1.25rem;">
                    <i class="fa-solid fa-moon"></i>
                </button>
                <button class="mobile-menu-btn" id="mobileMenuBtn">
                    <i class="fa-solid fa-bars"></i>
                </button>
            </div>
        </div>
    </nav>

    <!-- Main Content -->
    <main class="main-content">
        <section class="container" style="padding-top: 4rem;">
            
            <div style="text-align: center; margin-bottom: 3rem;">
                <h1>Transaction Scanner</h1>
                <p>Enter a Bitcoin Transaction Hash below to query the ML engine.</p>
            </div>

            <!-- Input Form Section -->
            <div class="glass-panel" style="max-width: 800px; margin: 0 auto 3rem auto;">
                <form id="detectForm">
                    <div style="display: grid; grid-template-columns: 1fr; gap: 1.5rem; margin-bottom: 2rem;">
                        <div class="form-group">
                            <label for="txId" class="form-label">Transaction ID (Hash)</label>
                            <input type="text" id="txId" class="form-control" placeholder="e.g. 4a5e1e4baab89f3a32518a88c31bc87f618f76673e2cc77ab2127b7afdeda33b" required>
                        </div>
                        
                        <div class="form-group">
                            <label for="modelSelect" class="form-label">Detection Model</label>
                            <select id="modelSelect" class="form-control">
                                <option value="gat">GAT (Graph Attention Network) - Best</option>
                                <option value="gcn">GCN (Graph Convolutional Network)</option>
                                <option value="graphsage">GraphSAGE</option>
                            </select>
                        </div>
                    </div>

                    <div style="display: flex; justify-content: flex-end;">
                        <button type="submit" class="btn btn-primary" id="detectBtn" style="width: 100%; font-size: 1.2rem; padding: 1rem;">
                            <i class="fa-solid fa-search"></i> Initialize Detection
                        </button>
                    </div>
                </form>
            </div>

            <!-- Loading Simulation Section -->
            <div id="loadingSection" class="glass-panel hidden" style="max-width: 800px; margin: 0 auto;">
                <div class="loader-wrapper">
                    <div class="circular-loader"></div>
                    <h3>Processing Graph Data...</h3>
                    <p style="text-align: center; max-width: 400px; font-size: 0.9rem;">Extracting node features, aggregating neighbor representations, and evaluating graph topology weights.</p>
                </div>
            </div>

            <!-- Fake Results Output Section (Revealed via JS) -->
            <div id="resultSection" class="hidden animate-fade-in-up" style="max-width: 800px; margin: 0 auto; display: flex; flex-direction: column; gap: 2rem;">
                
                <!-- Main Status Banner -->
                <div class="glass-panel" style="padding: 1.5rem; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;">
                    <div>
                        <h3 style="margin-bottom: 0.5rem;">Prediction Status</h3>
                        <span id="statusBadge" class="badge"></span>
                    </div>
                    
                    <div style="flex: 1; min-width: 250px; max-width: 350px;">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
                            <span style="font-size: 0.875rem; font-weight: 500;">Fraud Probability</span>
                            <span id="probValue" style="font-weight: 700;">0%</span>
                        </div>
                        <div class="progress-bg">
                            <div id="probFill" class="progress-fill" style="width: 0%; background: var(--bg-secondary);"></div>
                        </div>
                    </div>
                </div>

                <!-- Metrics Grid -->
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem;">
                    
                    <!-- Network Details -->
                    <div class="glass-panel">
                        <h3 style="display: flex; align-items: center; gap: 0.5rem; color: var(--neon-blue); margin-bottom: 1.5rem;">
                            <i class="fa-solid fa-hubspot"></i> Network Topography
                        </h3>
                        
                        <div style="display: flex; flex-direction: column; gap: 1rem;">
                            <div style="display: flex; justify-content: space-between; border-bottom: 1px solid var(--glass-border); padding-bottom: 0.5rem;">
                                <span>Total Degree Connected</span>
                                <span id="statConnections" style="font-weight: 700;">0</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; border-bottom: 1px solid var(--glass-border); padding-bottom: 0.5rem;">
                                <span>Incoming Trans. (Edges)</span>
                                <span id="statIncoming" style="color: var(--success-green); font-weight: 700;">0</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; border-bottom: 1px solid var(--glass-border); padding-bottom: 0.5rem;">
                                <span>Outgoing Trans. (Edges)</span>
                                <span id="statOutgoing" style="color: var(--warning-yellow); font-weight: 700;">0</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; padding-bottom: 0.5rem;">
                                <span>2-Hop Known Illicit Entities</span>
                                <span id="statConnectedFraud" class="text-danger" style="font-weight: 700;">0</span>
                            </div>
                        </div>
                    </div>

                    <!-- Explainable AI -->
                    <div class="glass-panel">
                        <h3 style="display: flex; align-items: center; gap: 0.5rem; color: var(--warning-yellow); margin-bottom: 1.5rem;">
                            <i class="fa-regular fa-comment-dots"></i> Explainable AI Output
                        </h3>
                        
                        <p id="aiReasoning" style="font-size: 1.05rem; line-height: 1.6; padding: 1rem; background: var(--bg-secondary); border-radius: 8px; border-left: 4px solid var(--neon-blue);">
                            Waiting for analysis...
                        </p>
                        
                        <button id="downloadPdfBtn" class="btn btn-secondary" style="width: 100%; margin-top: 1.5rem;">
                            <i class="fa-solid fa-file-pdf"></i> Download detailed report
                        </button>
                    </div>
                    
                </div>
            </div>

        </section>
    </main>

    <!-- Footer -->
    <footer>
        <div class="container" style="display: flex; flex-direction: column; align-items: center; gap: 1rem;">
            <div class="logo">
                <i class="fa-solid fa-shield-halved"></i> CryptoShield
            </div>
            <p>&copy; 2024 CryptoShield Project. For academic/placement demonstration.</p>
        </div>
    </footer>

    <!-- Custom JS -->
    <script src="js/script.js"></script>
</body>
</html>
