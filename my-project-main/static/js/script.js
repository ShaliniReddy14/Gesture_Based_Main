document.addEventListener("DOMContentLoaded", () => {
    const loginContainer = document.getElementById("login-container");
    const dashboardContainer = document.getElementById("dashboard-container");
    const infoContainer = document.getElementById("info-container");
    const errorMessage = document.getElementById("error-message");
    const recognizedNumber = document.getElementById("recognized-number");
    const videoElement = document.getElementById("video");
    const startWebcamBtn = document.getElementById("start-webcam-sidebar");
    const stopWebcamBtn = document.getElementById("stop-webcam-btn");
    const backToDashboardHomeBtn = document.getElementById("back-to-dashboard-home-btn");
    const homeBtn = document.getElementById("home");
    const gestureArea = document.getElementById("gesture-area");
    const logoutBtn = document.getElementById("logout");

    let webcamStream = null;
    let gestureInterval = null;

    // Show Dashboard and Hide Login on Successful Login
    const loginForm = document.getElementById("login-form");
    loginForm.addEventListener("submit", (event) => {
        event.preventDefault();

        const username = document.getElementById("username").value.trim();
        const password = document.getElementById("password").value.trim();
        const confirmPassword = document.getElementById("confirm-password").value.trim();

        if (password !== confirmPassword) {
            errorMessage.textContent = "Passwords do not match!";
            return;
        }

        loginContainer.style.display = "none";
        dashboardContainer.style.display = "flex";
    });
    

// Logout functionality
logoutBtn.addEventListener("click", () => {
    // Hide dashboard and show login page
    infoContainer.style.display = "none";
    dashboardContainer.style.display = "none";
    loginContainer.style.display = "block";
});


// Home functionality
homeBtn.addEventListener("click", () => {
    // Hide any other sections (like info-container) and show the dashboard
    infoContainer.style.display = "flex";
    dashboardContainer.style.display = "none";
});


    // Start Webcam
    startWebcamBtn.addEventListener("click", async (event) => {
        event.preventDefault();
        try {
            const response = await fetch("/api/start-webcam", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
            });

            if (response.ok) {
                console.log("Webcam started successfully!");
                await startWebcamStream();
                stopWebcamBtn.style.display = "block";
                startWebcamBtn.style.display = "none";

                // Start gesture recognition interval
                gestureInterval = setInterval(async () => {
                    try {
                        const response = await fetch("/gesture");
                        if (response.ok) {
                            const data = await response.json();
                            recognizedNumber.textContent = data.gesture;
                            console.log("Gesture recognized:", data.gesture);
                        } else {
                            console.error("Failed to fetch gesture prediction");
                        }
                    } catch (error) {
                        console.error("Error fetching gesture prediction:", error);
                    }
                }, 1000);
            } else {
                const error = await response.json();
                console.error("Failed to start webcam:", error.message);
            }
        } catch (error) {
            console.error("Error starting webcam:", error);
        }
    });

    // Stop Webcam
    stopWebcamBtn.addEventListener("click", async (event) => {
        event.preventDefault();
        try {
            const response = await fetch("/api/stop-webcam", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
            });

            if (response.ok) {
                console.log("Webcam stopped successfully!");
                stopWebcamStream();
                startWebcamBtn.style.display = "block";
                stopWebcamBtn.style.display = "none";

                // Stop gesture recognition interval
                if (gestureInterval) {
                    clearInterval(gestureInterval);
                    gestureInterval = null;
                }
            } else {
                const error = await response.json();
                console.error("Failed to stop webcam:", error.message);
            }
        } catch (error) {
            console.error("Error stopping webcam:", error);
        }
    });

    // Start webcam stream in video element
    // Start webcam stream in video element
async function startWebcamStream() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        videoElement.srcObject = stream;
        webcamStream = stream;
        videoElement.style.display = "block"; // Show the video element
        gestureArea.style.display = "block"; // Show gesture area
        console.log("Webcam stream started!");
    } catch (error) {
        if (error.name === "NotReadableError") {
            console.error("Error accessing webcam: Device is already in use.");
            alert("Webcam is currently in use by another application. Please close it and try again.");
        } else {
            console.error("Error accessing webcam:", error);
        }
    }
}


    // Stop webcam stream
    function stopWebcamStream() {
        if (webcamStream) {
            const tracks = webcamStream.getTracks();
            tracks.forEach((track) => track.stop());
            videoElement.srcObject = null;
            webcamStream = null;
        }
        console.log("Webcam stopped. Hiding video box.");
        videoElement.style.display = "none"; // Hide the video element
        gestureArea.style.display = "none"; // Hide gesture area
    }
});
