class ModelMetricsController < ApplicationController
  def index
    @model_metrics = ModelMetric.order(:mae)
  end
end
