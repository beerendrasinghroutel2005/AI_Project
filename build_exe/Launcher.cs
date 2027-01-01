using System;
using System.Diagnostics;
using System.IO;

class Launcher {
    static string Quote(string s) { return "\"" + s.Replace("\"", "\\\"") + "\""; }

    static string FindPython(string baseDir) {
        string[] candidates = new string[] {
            Path.Combine(baseDir, ".venv", "Scripts", "python.exe"),
            Path.Combine(baseDir, "venv", "Scripts", "python.exe"),
            @"C:\Users\beere\AppData\Local\Python\pythoncore-3.14-64\python.exe",
            @"C:\Users\beere\AppData\Local\Programs\Python\Python314\python.exe",
            @"C:\Users\beere\AppData\Local\Programs\Python\Python313\python.exe",
            @"C:\Users\beere\AppData\Local\Programs\Python\Python312\python.exe",
            @"C:\Python314\python.exe",
            @"C:\Python313\python.exe",
            @"C:\Python312\python.exe"
        };
        foreach (var c in candidates) { if (File.Exists(c)) return c; }
        try {
            var p = new Process();
            p.StartInfo.FileName = "where.exe";
            p.StartInfo.Arguments = "python";
            p.StartInfo.UseShellExecute = false;
            p.StartInfo.RedirectStandardOutput = true;
            p.StartInfo.CreateNoWindow = true;
            p.Start();
            string output = p.StandardOutput.ReadToEnd();
            p.WaitForExit(5000);
            foreach (var line in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)) {
                string t = line.Trim();
                if (File.Exists(t) && t.EndsWith("python.exe", StringComparison.OrdinalIgnoreCase)) return t;
            }
        } catch {}
        return "python";
    }

    static int Main() {
        try {
            string exePath = System.Reflection.Assembly.GetExecutingAssembly().Location;
            string baseDir = Path.GetDirectoryName(exePath);
            if (string.IsNullOrEmpty(baseDir)) baseDir = Directory.GetCurrentDirectory();
            baseDir = Path.GetFullPath(baseDir);

            string appPath = Path.Combine(baseDir, "app.py");
            if (!File.Exists(appPath)) {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("ERROR: app.py not found in: " + baseDir);
                Console.ResetColor();
                Console.WriteLine("Is exe ko project folder ke andar rakhein (jahan app.py hai).");
                Console.WriteLine("Press Enter to exit...");
                Console.ReadLine();
                return 1;
            }

            string python = FindPython(baseDir);
            var check = new Process();
            check.StartInfo.FileName = python;
            check.StartInfo.Arguments = "-c \"import streamlit; print(streamlit.__version__)\"";
            check.StartInfo.WorkingDirectory = baseDir;
            check.StartInfo.UseShellExecute = false;
            check.StartInfo.RedirectStandardOutput = true;
            check.StartInfo.RedirectStandardError = true;
            check.StartInfo.CreateNoWindow = true;
            check.Start();
            string ver = check.StandardOutput.ReadToEnd().Trim();
            string err = check.StandardError.ReadToEnd().Trim();
            check.WaitForExit(30000);

            if (check.ExitCode != 0) {
                Console.ForegroundColor = ConsoleColor.Red;
                Console.WriteLine("ERROR: Python/Streamlit not ready.");
                Console.ResetColor();
                Console.WriteLine("Python: " + python);
                if (!string.IsNullOrEmpty(err)) Console.WriteLine(err);
                Console.WriteLine();
                Console.WriteLine("Fix: install requirements, then run again:");
                Console.WriteLine("  " + Quote(python) + " -m pip install -r requirements.txt");
                Console.WriteLine();
                Console.WriteLine("Press Enter to exit...");
                Console.ReadLine();
                return 2;
            }

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.WriteLine("==============================================");
            Console.WriteLine("  Solid Rocket Nozzle Performance Analysis");
            Console.WriteLine("  (Physics + ML Dashboard)");
            Console.WriteLine("==============================================");
            Console.ResetColor();
            Console.WriteLine("Project  : " + baseDir);
            Console.WriteLine("Python   : " + python);
            Console.WriteLine("Streamlit: " + ver);
            Console.WriteLine();
            Console.WriteLine("Starting dashboard... Browser will open automatically.");
            Console.WriteLine("Close this window to stop the app.");
            Console.WriteLine();

            var psi = new ProcessStartInfo();
            psi.FileName = python;
            psi.Arguments = "-m streamlit run " + Quote(appPath) + " --server.headless false --browser.gatherUsageStats false";
            psi.WorkingDirectory = baseDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = false;
            psi.EnvironmentVariables["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false";
            var proc = Process.Start(psi);
            proc.WaitForExit();
            return proc.ExitCode;
        } catch (Exception ex) {
            Console.ForegroundColor = ConsoleColor.Red;
            Console.WriteLine("Launcher failed: " + ex.ToString());
            Console.ResetColor();
            Console.WriteLine("Press Enter to exit...");
            Console.ReadLine();
            return 99;
        }
    }
}
