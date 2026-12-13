import { LaunchType, LocalStorage, getPreferenceValues, launchCommand } from "@raycast/api";
import { execFile, spawn } from "node:child_process";
import { readFile, utimes, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

interface Prefs {
  summarize?: boolean;
  notify?: boolean;
  meetingsDir?: string;
  ytccPath?: string;
}

export interface Status {
  recording: boolean;
  dir?: string;
  title?: string | null;
  started_at?: string;
  elapsed_sec?: number;
  error?: string;
}

export interface Detection {
  meeting: boolean;
  recording?: boolean;
  apps: { bundle_id: string; pid: number; name: string }[];
}

export const prefs = () => getPreferenceValues<Prefs>();

// Raycast starts commands with a minimal PATH, while ytcc needs ffmpeg,
// swiftc and claude from the user's environment. Ask the login shell once
// and cache the answer.
const ENV_KEY = "shell-env-v2";

interface ShellEnv {
  path: string;
  ytcc: string;
  stateHome: string; // $XDG_STATE_HOME, often empty
}

async function shellEnv(): Promise<ShellEnv> {
  const cached = await LocalStorage.getItem<string>(ENV_KEY);
  if (cached) return JSON.parse(cached) as ShellEnv;

  const shell = process.env.SHELL || "/bin/zsh";
  const { stdout } = await execFileAsync(
    shell,
    ["-lic", 'printf "\\n__ytcc_env__\\n%s\\n%s\\n%s\\n" "$PATH" "$(command -v ytcc)" "$XDG_STATE_HOME"'],
    { timeout: 30_000 },
  );
  const [path = "", ytcc = "", stateHome = ""] = (stdout.split("__ytcc_env__\n")[1] ?? "").split("\n");
  const env = { path, ytcc, stateHome };
  if (env.path) await LocalStorage.setItem(ENV_KEY, JSON.stringify(env));
  return env;
}

async function ytccCommand(env: ShellEnv): Promise<string> {
  const command = prefs().ytccPath?.trim() || env.ytcc;
  if (!command) throw new Error("ytcc not found in your login shell; set the “ytcc command” preference.");
  return command;
}

const childEnv = (env: ShellEnv) => ({ ...process.env, PATH: env.path || process.env.PATH });

/** Run ytcc and return its stdout; errors carry ytcc's own message. */
export async function ytcc(args: string[], timeoutMs = 180_000): Promise<string> {
  for (let attempt = 0; ; attempt++) {
    const env = await shellEnv();
    const command = await ytccCommand(env);
    try {
      const { stdout } = await execFileAsync(command, args, {
        env: childEnv(env),
        timeout: timeoutMs,
      });
      return stdout;
    } catch (error) {
      const err = error as NodeJS.ErrnoException & { stderr?: string };
      if (err.code === "ENOENT" && attempt === 0) {
        await LocalStorage.removeItem(ENV_KEY); // PATH changed; look it up again
        continue;
      }
      const message = err.stderr?.trim().split("\n").pop()?.replace(/^Error: /, "");
      throw new Error(message || err.message);
    }
  }
}

// The menu bar refreshes every 10 s, so it reads ytcc's state files instead
// of starting ytcc. Each `ytcc record detect` makes coreaudiod spend ~0.3 s
// of CPU on a new client; `ytcc record watch` is one long-lived client that
// rewrites detect.json only when something changes.

async function stateDir(): Promise<string> {
  const { stateHome } = await shellEnv();
  return join(stateHome || join(homedir(), ".local", "state"), "ytcc");
}

async function readJSON<T>(path: string): Promise<T | undefined> {
  try {
    return JSON.parse(await readFile(path, "utf8")) as T;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
}

function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
}

/** Same as `ytcc record status`, read from recording.json. */
export async function status(): Promise<Status> {
  const rec = await readJSON<Status & { pid: number }>(join(await stateDir(), "recording.json"));
  if (!rec) return { recording: false };
  const recording = alive(rec.pid);
  const started = new Date(rec.started_at ?? Date.now()).getTime(); // local time, as ytcc writes it
  return {
    ...rec,
    recording,
    elapsed_sec: Math.round((Date.now() - started) / 1000),
    ...(recording ? {} : { error: "The recorder stopped unexpectedly; `ytcc record stop` saves what was recorded." }),
  };
}

/** Apps using the microphone, from the watcher; starts one when none is running. */
export async function detect(): Promise<Detection> {
  const dir = await stateDir();
  const heartbeat = join(dir, "detect.heartbeat");
  const now = new Date();
  await utimes(heartbeat, now, now).catch(() => writeFile(heartbeat, "").catch(() => undefined));
  const watched = await readJSON<Detection & { pid: number }>(join(dir, "detect.json"));
  if (watched && alive(watched.pid)) return watched;
  await startWatcher();
  return JSON.parse(await ytcc(["record", "detect"])) as Detection; // until the watcher is up
}

async function startWatcher(): Promise<void> {
  const env = await shellEnv();
  // Its own session, so it outlives this command; it exits by itself once
  // the heartbeat above is 15 min old (menu bar item disabled). A second
  // watcher started by a race exits at once.
  const child = spawn(await ytccCommand(env), ["record", "watch", "--idle-timeout", "900"], {
    detached: true,
    stdio: "ignore",
    env: childEnv(env),
  });
  child.on("error", () => undefined);
  child.unref();
}

export async function startRecording(title?: string): Promise<void> {
  const p = prefs();
  const args = ["record", "start"];
  if (title?.trim()) args.push("--title", title.trim());
  if (p.summarize) args.push("--summarize");
  if (p.meetingsDir?.trim()) args.push("--dir", expandHome(p.meetingsDir.trim()));
  await ytcc(args);
}

export async function stopRecording(transcribe = true): Promise<void> {
  await ytcc(transcribe ? ["record", "stop"] : ["record", "stop", "--no-transcribe"]);
}

export function meetingsDir(): string {
  const dir = prefs().meetingsDir?.trim();
  return dir ? expandHome(dir) : join(homedir(), "Meetings");
}

function expandHome(path: string): string {
  return path.startsWith("~/") ? join(homedir(), path.slice(2)) : path;
}

export async function notify(title: string, message: string): Promise<void> {
  const script = `display notification ${JSON.stringify(message)} with title ${JSON.stringify(title)}`;
  await execFileAsync("osascript", ["-e", script]).catch(() => undefined);
}

/** Refresh the menu bar item after a change made elsewhere. */
export async function refreshMenuBar(): Promise<void> {
  await launchCommand({ name: "menu-bar", type: LaunchType.Background }).catch(() => undefined);
}

export const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));
