class TrainingJobsController < ApplicationController
  def index
    @training_jobs = TrainingJob.order(created_at: :desc)
  end

  def show
    @training_job = TrainingJob.find(params[:id])
  end

  def start
    existing = TrainingJob.where(status: "running").first
    if existing
      redirect_to training_jobs_path, alert: "A training job is already running (##{existing.id})."
      return
    end

    job = TrainingJob.create!(status: "pending", started_at: Time.current)

    # Kick off training in background via system call
    ml_dir = Rails.root.join("ml").to_s
    log_file = Rails.root.join("log", "training_#{job.id}.log").to_s

    pid = spawn(
      { "TRAINING_JOB_ID" => job.id.to_s },
      "bash", "-c",
      "cd #{ml_dir} && python3 train_model.py --job-id #{job.id} >> #{log_file} 2>&1",
      pgroup: true
    )
    Process.detach(pid)

    job.update!(status: "running")
    redirect_to training_jobs_path, notice: "Training started (Job ##{job.id}). Check logs for progress."
  end

  def download_pretrained
    job = TrainingJob.create!(status: "downloading", started_at: Time.current)

    ml_dir = Rails.root.join("ml").to_s
    log_file = Rails.root.join("log", "pretrained_#{job.id}.log").to_s

    pid = spawn(
      "bash", "-c",
      "cd #{ml_dir} && python3 fallback_model.py >> #{log_file} 2>&1",
      pgroup: true
    )
    Process.detach(pid)

    redirect_to training_jobs_path, notice: "Downloading pre-trained model (Job ##{job.id})..."
  end
end
