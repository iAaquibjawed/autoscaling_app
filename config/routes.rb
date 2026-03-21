Rails.application.routes.draw do
  root "dashboard#index"

  get  "dashboard",          to: "dashboard#index"
  get  "dashboard/metrics",  to: "dashboard#metrics"

  resources :predictions, only: [:index, :create]
  post "predictions/batch",  to: "predictions#batch"

  resources :model_metrics, only: [:index]

  resources :training_jobs, only: [:index, :show] do
    collection do
      post :start
      post :download_pretrained
    end
  end

  namespace :api do
    post "predict",        to: "ml#predict"
    get  "model_status",   to: "ml#model_status"
    get  "shap",           to: "ml#shap"
  end

  get "up" => "rails/health#show", as: :rails_health_check
end
