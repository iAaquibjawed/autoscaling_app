class DashboardController < ApplicationController
  def index
    @api_available = MlApiService.available?
    @model_status  = MlApiService.model_status

    @recent_predictions  = Prediction.order(created_at: :desc).limit(20)
    @best_model          = ModelMetric.where(deployed: true).first || ModelMetric.order(:mae).first
    @latest_training_job = TrainingJob.order(created_at: :desc).first

    @scaling_counts = Prediction.group(:scaling_decision).count
    @cpu_series     = Prediction.order(created_at: :asc).last(50)
                                .map { |p| [p.created_at.to_i * 1000, p.cpu_predicted.round(4)] }
    @memory_series  = Prediction.order(created_at: :asc).last(50)
                                .map { |p| [p.created_at.to_i * 1000, p.memory_predicted.round(4)] }
  end

  def metrics
    @model_metrics = ModelMetric.order(:mae)
  end
end
