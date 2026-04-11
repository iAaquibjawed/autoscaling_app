class PredictionsController < ApplicationController
  def index
    @predictions = Prediction.order(created_at: :desc).limit(100)
  end

  def create
    horizon = params[:horizon]&.to_i || 5
    features = build_features_from_params(params)

    begin
      result = MlApiService.predict(features: features, horizon: horizon)

      @prediction = Prediction.create!(
        ml_model:          result["model"],
        cpu_predicted:     result["cpu_predicted"],
        memory_predicted:  result["memory_predicted"],
        scaling_decision:  result["scaling_decision"],
        confidence:        result["confidence"],
        forecast_horizon:  horizon,
        mae:               result["mae"],
        rmse:              result["rmse"],
        shap_values:       result["shap_values"].to_json
      )

      render json: @prediction, status: :created
    rescue MlApiService::ApiUnavailableError => e
      render json: { error: "ML API unavailable: #{e.message}" }, status: :service_unavailable
    end
  end

  def batch
    horizon   = params[:horizon]&.to_i || 5
    count     = [params[:count]&.to_i || 10, 50].min
    results   = []

    count.times do
      features = synthetic_features
      begin
        result = MlApiService.predict(features: features, horizon: horizon)
        pred = Prediction.create!(
          ml_model:         result["model"],
          cpu_predicted:    result["cpu_predicted"],
          memory_predicted: result["memory_predicted"],
          scaling_decision: result["scaling_decision"],
          confidence:       result["confidence"],
          forecast_horizon: horizon,
          mae:              result["mae"],
          rmse:             result["rmse"],
          shap_values:      result["shap_values"].to_json
        )
        results << pred
      rescue MlApiService::ApiUnavailableError
        break
      end
    end

    redirect_to predictions_path, notice: "Generated #{results.size} predictions."
  end

  private

  def build_features_from_params(params)
    {
      cpu_rate:         params[:cpu_rate]&.to_f         || rand(0.1..0.9).round(4),
      memory_usage:     params[:memory_usage]&.to_f     || rand(0.1..0.9).round(4),
      disk_io:          params[:disk_io]&.to_f          || rand(0.0..0.3).round(4),
      task_priority:    params[:task_priority]&.to_i    || [0, 1, 2, 3].sample,
      scheduling_class: params[:scheduling_class]&.to_i || [0, 1, 2].sample
    }
  end

  def synthetic_features
    {
      cpu_rate:         rand(0.05..0.95).round(4),
      memory_usage:     rand(0.05..0.95).round(4),
      disk_io:          rand(0.0..0.4).round(4),
      task_priority:    rand(0..3),
      scheduling_class: rand(0..2)
    }
  end
end
