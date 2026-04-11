class Api::MlController < ApplicationController
  skip_before_action :verify_authenticity_token

  def predict
    features = params.permit(:cpu_rate, :memory_usage, :disk_io, :task_priority, :scheduling_class).to_h
    horizon  = params[:horizon]&.to_i || 5

    result = MlApiService.predict(features: features, horizon: horizon)
    render json: result
  rescue MlApiService::ApiUnavailableError => e
    render json: { error: e.message }, status: :service_unavailable
  end

  def model_status
    render json: MlApiService.model_status
  end

  def shap
    features = params.permit(:cpu_rate, :memory_usage, :disk_io, :task_priority, :scheduling_class).to_h
    result   = MlApiService.shap_values(features: features)
    render json: result
  rescue MlApiService::ApiUnavailableError => e
    render json: { error: e.message }, status: :service_unavailable
  end
end
