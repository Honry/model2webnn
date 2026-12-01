// The camera of the chat page (a package with an image tower): a preview docked above the composer, a snapshot button that adds the current frame as a picture chip, the option to send the current view with every
// message, the plain error messages, and the privacy indicator. A camera frame is just another picture source: createImageBitmap(video) -> attachments.add(bitmap, name, { camera: true }).
//
//   const camera = createCameraUi({ byId, attachments, log, onChange })
//   camera.open() / close()            show the preview and start the stream / stop it and hide the preview      camera.active    a live stream is running
//   camera.auto                        "send the current camera view with every message" is on     camera.attachCurrent()   capture the current frame and attach it (the page calls it when a message is sent)
//   camera.estimate()                  { tokens, camera: true } what the automatic frame will add to the prompt (for the context meter)      camera.stop()   stop the tracks (a model change, the page unloads)
// The preview is mirrored for a user-facing camera, the captured frame never is (the model must see the real scene). The tracks stop when the preview is closed, when the tab is hidden (they come back with the user's
// choice when it is shown again), when the page unloads.
import { cameraErrorText } from "./camera-logic.js?v=1";

const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
const svgIcon = (name) => { const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), use = document.createElementNS("http://www.w3.org/2000/svg", "use"); svg.setAttribute("class", "ic"); use.setAttribute("href", `#i-${name}`); svg.append(use); return svg; };
export const PRIVACY_NOTE = "Frames are processed in your browser and are not uploaded.";

export function createCameraUi({ byId, attachments, log = () => {}, onChange = () => {}, onClose = () => {}, onStream = () => {} }) {
    const dock = byId("camDock"), video = byId("camVideo"), errorBox = byId("camError"), tag = byId("cameraTag"), devicesBox = byId("camDevices"), autoBox = byId("camAuto"), button = byId("cameraButton");
    let stream = null, deviceId = "", wanted = false, resumeOnReturn = false, starting = null;
    const api = {
        get active() { return !!stream && stream.getVideoTracks().some((t) => t.readyState === "live"); },
        get open() { return wanted; },
        get auto() { return autoBox.checked; },
        get video() { return video; },
        get stream() { return stream; },
        deviceId: () => deviceId,
    };

    function showError(error) {
        const text = typeof error === "string" ? error : cameraErrorText(error, { secure: window.isSecureContext !== false && !!navigator.mediaDevices?.getUserMedia });
        errorBox.textContent = text; errorBox.hidden = false; video.hidden = true;
        log("warning", `camera: ${String(error?.name ?? "")} ${String(error?.message ?? error)}`.trim());
    }
    function stopTracks() {
        for (const track of stream?.getTracks() ?? []) track.stop();
        stream = null; video.srcObject = null; tag.hidden = true; onStream(false);
        dock.classList.remove("on"); byId("camCapture").disabled = true; updateArmed();
    }
    async function renderDevices() {
        devicesBox.replaceChildren();
        let list = [];
        try { list = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput"); } catch { /* labels need a permission: not available */ }
        devicesBox.hidden = list.length < 2; const group = devicesBox.closest(".opt-group"); if (group) group.hidden = list.length < 2;   // the Camera group of the options only with several cameras
        list.forEach((device, index) => {
            const chip = el("button", "cg-item", device.label || `Camera ${index + 1}`); chip.type = "button";
            const on = device.deviceId === deviceId || (!deviceId && stream?.getVideoTracks()[0]?.getSettings().deviceId === device.deviceId);
            chip.classList.toggle("on", on); chip.setAttribute("aria-pressed", String(on));
            chip.onclick = () => { if (!on) { deviceId = device.deviceId; start(); } };
            devicesBox.append(chip);
        });
    }
    async function start() {
        wanted = true;   // closed and opened again while the permission prompt is open: the pending start must keep the camera
        if (starting) return starting;
        starting = (async () => {
            stopTracks(); errorBox.hidden = true; video.hidden = false; dock.hidden = false; wanted = true; button.setAttribute("aria-pressed", "true");
            if (!navigator.mediaDevices?.getUserMedia) { showError(cameraErrorText(null, { secure: false })); return false; }
            const video_ = deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } } : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" };
            try { stream = await navigator.mediaDevices.getUserMedia({ video: video_, audio: false }); }
            catch (error) { stream = null; showError(error); return false; }
            if (!wanted) { stopTracks(); return false; }   // closed while the permission prompt was open
            const settings = stream.getVideoTracks()[0]?.getSettings?.() ?? {};
            video.classList.toggle("mirror", settings.facingMode !== "environment");   // a user-facing (or unknown) camera is shown like a mirror; the captured frame is not mirrored
            video.srcObject = stream; video.muted = true;
            try { await video.play(); } catch { /* autoplay is allowed for a muted stream */ }
            tag.hidden = false; dock.classList.add("on"); byId("camCapture").disabled = false; onStream(true); updateArmed();
            stream.getVideoTracks()[0]?.addEventListener("ended", () => { if (stream) { stopTracks(); showError("The camera was disconnected."); } });
            await renderDevices();
            log("camera_started", `Camera started${settings.width ? ` (${settings.width}x${settings.height})` : ""}`, { width: settings.width, height: settings.height });
            return true;
        })().finally(() => { starting = null; });
        return starting;
    }
    api.start = start;
    api.show = () => start();
    api.close = () => { wanted = false; resumeOnReturn = false; stopTracks(); dock.hidden = true; errorBox.hidden = true; devicesBox.replaceChildren(); button.setAttribute("aria-pressed", "false"); onClose(); onChange(); };
    api.stop = () => { stopTracks(); };
    api.toggle = () => (wanted ? api.close() : start());
    /** the current frame as a bitmap of the real scene (not mirrored) */
    api.frame = async () => {
        if (!api.active || video.readyState < 2 || !video.videoWidth) throw new Error("camera frame not ready");
        return createImageBitmap(video);
    };
    api.capture = async () => {   // the snapshot button: the frame becomes a picture chip, the camera stays on
        try { const bitmap = await api.frame(); attachments.add(bitmap, `Camera ${new Date().toLocaleTimeString([], { hour12: false })}`, { snapshot: true }); }   // a picture the user took: never left out of later prompts (only the frames camAuto attaches are)
        catch (error) { showError(cameraErrorText(error)); }
    };
    api.attachCurrent = async () => {
        try { attachments.add(await api.frame(), `Camera ${new Date().toLocaleTimeString([], { hour12: false })}`, { camera: true, auto: true }); return true; }   // auto: attached by the option, shown in the message as "sent with this message"
        catch (error) { log("warning", `camera frame not attached: ${error.message}`); return false; }
    };
    api.estimate = () => (api.active && video.videoWidth ? attachments.estimate(video.videoWidth, video.videoHeight, { camera: true }) : null);

    // controls
    button.onclick = () => api.toggle();
    byId("camCapture").onclick = () => api.capture();
    byId("camClose").onclick = () => api.close();
    // "Send camera view with each message": while it is ticked the composer says so (a chip with a live thumbnail when the camera is on, a muted one when it is off), the option explains itself when the camera is off,
    // and the first time it is ticked an example shows what to do
    const armed = byId("camArmed"), hint = byId("camAutoHint"), example = byId("camAutoExample");
    let armedTimer = 0;
    function updateArmed() {
        const on = autoBox.checked, live = api.active;
        armed.hidden = !on; hint.hidden = !on || live;
        clearInterval(armedTimer); armedTimer = 0;
        onChange();   // the page refreshes what depends on it (the example of the empty box, the context meter)
        if (!on) { armed.replaceChildren(); return; }
        const chip = el("div", `chip armed${live ? "" : " off"}`), text = el("span", "chip-text"), remove = el("button", "chip-x");
        text.append(el("b", "", live ? "Camera view attached on send" : "Camera is off"), el("small", "", live ? "Every message gets the current picture" : "Nothing is attached while it is off"));
        remove.type = "button"; remove.title = "Stop attaching the camera view"; remove.setAttribute("aria-label", "Stop attaching the camera view"); remove.append(svgIcon("close"));
        remove.onclick = () => { autoBox.checked = false; autoBox.onchange(); };
        if (live) {   // a small live picture of what would be sent
            const thumb = el("span", "cthumb"), canvas = el("canvas"); canvas.height = 72; canvas.width = 96; thumb.append(canvas);
            const draw = () => { if (video.videoWidth) { canvas.width = Math.round(72 * video.videoWidth / video.videoHeight); canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height); } };
            draw(); armedTimer = setInterval(draw, 500);
            chip.append(thumb);
        } else { const icon = el("span", "cicon"); icon.append(svgIcon("camera")); chip.append(icon); }
        chip.append(text, remove);
        armed.replaceChildren(chip);
    }
    byId("camAutoOn").onclick = () => api.start();
    autoBox.onchange = () => {
        if (autoBox.checked && !localStorage.getItem("m2w.camAutoExample")) { example.hidden = false; try { localStorage.setItem("m2w.camAutoExample", "1"); } catch { /* private mode: the example shows each time */ } }
        if (!autoBox.checked) example.hidden = true;
        updateArmed();
    };
    updateArmed();
    // the tracks go when the tab is hidden and when the page unloads; they come back only when the user had the preview open
    document.addEventListener("visibilitychange", () => {
        if (document.hidden && api.active) { resumeOnReturn = wanted; stopTracks(); }
        else if (!document.hidden && resumeOnReturn) { resumeOnReturn = false; start(); }
    });
    window.addEventListener("pagehide", () => stopTracks());
    return api;
}
