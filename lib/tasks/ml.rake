namespace :ml do
  desc "Sync model metrics from ml/models/metrics.json into the database"
  task sync_metrics: :environment do
    require "json"
    path = Rails.root.join("ml", "models", "metrics.json")
    unless path.exist?
      puts "metrics.json not found at #{path}. Run train_model.py first."
      next
    end

    metrics = JSON.parse(File.read(path))
    ModelMetric.delete_all
    metrics.each do |name, m|
      ModelMetric.create!(
        ml_model:         name,
        mae:              m["mae"].to_f,
        rmse:             m["rmse"].to_f,
        precision_score:  m["precision"].to_f,
        recall_score:     m["recall"].to_f,
        f1_score:         m["f1"].to_f,
        training_samples: m["training_samples"].to_i,
        status:           "trained",
        deployed:         m["deployed"] == true
      )
      puts "  Synced #{name}: MAE=#{m["mae"]}"
    end
    puts "Done. #{metrics.size} model(s) synced."
  end

  desc "Check ML API health"
  task health: :environment do
    require "net/http"
    url = URI(ENV.fetch("ML_API_URL", "http://localhost:5001") + "/health")
    begin
      res = Net::HTTP.get_response(url)
      puts res.code == "200" ? "ML API is UP: #{res.body}" : "ML API returned #{res.code}"
    rescue => e
      puts "ML API UNREACHABLE: #{e.message}"
    end
  end

  desc "Start the ML Flask API server in background"
  task start_api: :environment do
    ml_dir  = Rails.root.join("ml")
    log     = Rails.root.join("log", "ml_api.log")
    pid_file = Rails.root.join("tmp", "pids", "ml_api.pid")

    if pid_file.exist?
      pid = pid_file.read.strip.to_i
      begin
        Process.kill(0, pid)
        puts "ML API already running (PID #{pid})"
        next
      rescue Errno::ESRCH
        pid_file.delete
      end
    end

    puts "Starting ML API on port 5001..."
    pid = spawn("bash", "-c", "cd #{ml_dir} && python3 serve_api.py >> #{log} 2>&1",
                pgroup: true)
    Process.detach(pid)
    File.write(pid_file, pid)
    puts "ML API started (PID #{pid}). Log: #{log}"
  end

  desc "Stop the ML Flask API server"
  task stop_api: :environment do
    pid_file = Rails.root.join("tmp", "pids", "ml_api.pid")
    unless pid_file.exist?
      puts "No PID file found."
      next
    end
    pid = pid_file.read.strip.to_i
    begin
      Process.kill("TERM", -Process.getpgid(pid))
      pid_file.delete
      puts "ML API stopped (PID #{pid})"
    rescue => e
      puts "Could not stop ML API: #{e.message}"
    end
  end
end
