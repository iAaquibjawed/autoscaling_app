class MlApiService
  include HTTParty

  BASE_URL = ENV.fetch("ML_API_URL", "http://localhost:5001")
  base_uri BASE_URL

  class ApiUnavailableError < StandardError; end

  def self.predict(features:, horizon: 5)
    response = post("/predict", body: { features: features, horizon: horizon }.to_json,
                                headers: { "Content-Type" => "application/json" },
                                timeout: 30)
    raise ApiUnavailableError, "HTTP #{response.code}" unless response.success?
    JSON.parse(response.body)
  rescue Net::OpenTimeout, Errno::ECONNREFUSED, SocketError => e
    raise ApiUnavailableError, e.message
  end

  def self.model_status
    response = get("/model_status", timeout: 10)
    return { "status" => "unavailable" } unless response.success?
    JSON.parse(response.body)
  rescue Net::OpenTimeout, Errno::ECONNREFUSED, SocketError
    { "status" => "unavailable" }
  end

  def self.shap_values(features:)
    response = post("/shap", body: { features: features }.to_json,
                             headers: { "Content-Type" => "application/json" },
                             timeout: 30)
    raise ApiUnavailableError, "HTTP #{response.code}" unless response.success?
    JSON.parse(response.body)
  rescue Net::OpenTimeout, Errno::ECONNREFUSED, SocketError => e
    raise ApiUnavailableError, e.message
  end

  def self.available?
    response = get("/health", timeout: 5)
    response.success?
  rescue
    false
  end
end
